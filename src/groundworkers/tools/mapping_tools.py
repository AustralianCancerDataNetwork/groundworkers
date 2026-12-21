from __future__ import annotations

from functools import partial
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError

from groundworkers.base.ancestry import (
    AncestorDepth,
    AncestorLimit,
    AncestorOffset,
    ConceptIds,
    ConstraintIds,
    PositiveConceptId,
    SharedAncestorReply,
)
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import (
    DescendantLimit,
    EmbeddingNeighborLimit,
    NeighborLimit,
    ResultLimit,
)
from groundworkers.base.replies import (
    ToolReply,
    describe_truncation,
    fit_search_reply,
    response_size_truncation,
)
from groundworkers.base.results import TOOL_RESPONSE_BUDGET_BYTES, trim_response_lists
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.base.sql import NormalizationProfile
from groundworkers.services import MappingService
from groundworkers.services.mapping import (
    MAX_CANDIDATES_PER_CHANNEL,
    MappingExpressionItem,
)
from groundworkers.toolsets import Toolset

# Exploratory sections give way before the hierarchy the review depends on.
_CONTEXT_TRIM_ORDER = ("neighbors", "embedding_neighbors", "descendants", "ancestors")


class NormalizedSearchReply(ToolReply):
    query: str
    normalized_query: str
    normalization_profile: NormalizationProfile
    normalization_steps: list[str]
    plan: str
    results: list[dict[str, Any]]


class CandidateBundleReply(ToolReply):
    query: str
    constraints: dict[str, Any]
    channels: dict[str, dict[str, Any]]
    standardized_candidates: list[dict[str, Any]]
    candidate_union: list[dict[str, Any]]


class NearestAncestorReply(ToolReply):
    status: Literal["ok", "ambiguous", "no_match"]
    seed_candidates: list[dict[str, Any]]
    selected_parent: dict[str, Any] | None
    selection_reason: str
    alternative_parents: list[dict[str, Any]]
    path_to_parent: list[dict[str, Any]] | None = None


class MappingContextReply(ToolReply):
    concept: dict[str, Any]
    standard_mapping: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    ancestors: list[dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    ancestor_scope: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    descendants: list[dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    descendant_scope: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    relationship_summary: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    neighbors: list[dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    embedding_neighbors: list[dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    size_limited: bool


class MapToValueReply(ToolReply):
    source_concept: dict[str, Any]
    maps_to_value: list[dict[str, Any]]


class MappingExpressionOutcome(MappingExpressionItem):
    status: Literal["ok", "error"]
    error: dict[str, Any] | None = None


class MappingExpressionReply(ToolReply):
    item_fields = ("expression_items",)

    expression_items: list[MappingExpressionOutcome]
    resolved_concept_ids: list[PositiveConceptId]
    resolved_concepts: list[dict[str, Any]]
    excluded_concepts: list[dict[str, Any]]
    counts: dict[str, int]


def _raise_oversized_result(result: dict[str, Any], target: str) -> None:
    if result.get("error"):
        raise GroundworkersError(
            "QUERY_ERROR",
            "The mapping reply exceeds the response size budget.",
            target=target,
            hint="Use a narrower request.",
        )


def _invalid_field(exc: ValueError, default: str) -> str:
    """Name the argument a request validation error points at."""
    if isinstance(exc, ValidationError):
        for error in exc.errors():
            loc = error.get("loc") or ()
            if loc:
                return ".".join(str(part) for part in loc)
    return default


def _fit_shared_ancestor(response: dict[str, Any]) -> dict[str, Any]:
    page = response["page"]
    total = response["common_candidate_count"]
    if page["has_more"]:
        marker = describe_truncation(
            "limit",
            returned=page["returned"],
            total=total,
            next_offset=page["offset"] + page["returned"],
        )
        assert marker is not None
        response["truncation"] = marker.model_dump(exclude_none=True)

    def mark(candidate: dict[str, Any]) -> None:
        returned = len(candidate["common_ancestors"])
        offset = page["offset"] + returned
        candidate["page"] = {**page, "returned": returned, "has_more": offset < total}
        marker = response_size_truncation(
            ({"returned": returned, "total": total, "next_offset": offset}, True),
            list_key="common_ancestors",
        )
        assert marker is not None
        candidate["truncation"] = marker.model_dump(exclude_none=True)

    fitted, trimmed = trim_response_lists(
        response, ("common_ancestors",), update_trimmed=mark
    )
    _raise_oversized_result(fitted, "limit")
    if trimmed and not fitted["common_ancestors"]:
        raise GroundworkersError(
            "QUERY_ERROR",
            "No common ancestor fits within the response size budget.",
            target="limit",
            hint="Narrow the requested constraints.",
        )
    return fitted


def _fit_expression(response: dict[str, Any]) -> dict[str, Any]:
    # Size the validated item representation and leave room for MCP's default echo.
    response = {
        **response,
        "expression_items": [
            MappingExpressionOutcome.model_validate(item).model_dump(mode="json")
            for item in response["expression_items"]
        ],
        "effective_params": {"resolve_to_standard": True},
    }
    keys = ("excluded_concepts", "resolved_concepts")
    # Totals come from the database; the lists hold only the first concepts.
    total = response["counts"]["resolved"] + response["counts"]["excluded"]

    def mark(candidate: dict[str, Any]) -> None:
        candidate["resolved_concept_ids"] = [
            row["concept_id"] for row in candidate["resolved_concepts"]
        ]
        marker = response_size_truncation(
            (
                {"returned": sum(len(candidate[key]) for key in keys), "total": total},
                True,
            ),
            list_key="resolved_concepts",
        )
        assert marker is not None
        candidate["truncation"] = marker.model_dump()

    fitted, trimmed = trim_response_lists(response, keys, update_trimmed=mark)
    returned = sum(len(fitted[key]) for key in keys)
    if not trimmed and returned < total:
        # The lists fit but the database fetch stopped at its row limit.
        marker = describe_truncation("limit", returned=returned, total=total)
        assert marker is not None
        fitted = {**fitted, "truncation": marker.model_dump()}
    _raise_oversized_result(fitted, "items")
    if trimmed and total and not any(fitted[key] for key in keys):
        raise GroundworkersError(
            "QUERY_ERROR",
            "No resolved or excluded concepts fit within the response budget.",
            target="items",
            hint="Use fewer or narrower expression items.",
        )
    fitted.pop("effective_params")
    return fitted


def _mark_context_trimmed(original: dict[str, Any], candidate: dict[str, Any]) -> None:
    cut = [
        key
        for key in _CONTEXT_TRIM_ORDER
        if key in original and len(candidate[key]) < len(original[key])
    ]
    for key, scope in (
        ("ancestors", "ancestor_scope"),
        ("descendants", "descendant_scope"),
    ):
        if key in cut:
            candidate[scope] = {**original[scope], "truncated": True}
    kept = "; ".join(
        f"{key} kept {len(candidate[key])} of {len(original[key])}" for key in cut
    )
    candidate["size_limited"] = True
    counts = {
        "returned": sum(len(candidate.get(key, [])) for key in _CONTEXT_TRIM_ORDER),
        "total": sum(len(original.get(key, [])) for key in _CONTEXT_TRIM_ORDER),
    }
    marker = response_size_truncation((counts, True), list_key="neighbors")
    assert marker is not None
    candidate["truncation"] = marker.model_dump(exclude_none=True)
    candidate["warnings"] = [
        *original.get("warnings", []),
        f"Response cut to fit {TOOL_RESPONSE_BUDGET_BYTES // 1024} KB: {kept}. "
        "Lower the limits or leave out sections.",
    ]


def _fit_mapping_context(response: dict[str, Any]) -> dict[str, Any]:
    response = {**response, "size_limited": False}
    result, _ = trim_response_lists(
        response,
        _CONTEXT_TRIM_ORDER,
        update_trimmed=partial(_mark_context_trimmed, response),
    )
    _raise_oversized_result(result, "concept_id")
    return result


def register_mapping_tools(
    server: GroundworkersMCPServer, mapping_service: MappingService
) -> None:
    @server.tool(
        "concept_search_normalized",
        toolsets=(Toolset.SEARCH,),
        required_backends=("omop_graph",),
        cost_class="scan",
        data_class="vocabulary",
        result_model=NormalizedSearchReply,
    )
    def concept_search_normalized(
        query: Annotated[str, Field(description="Text to match after normalization.")],
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Exact vocabulary_id filter.")
        ] = None,
        parent_ids: Annotated[
            list[PositiveConceptId] | None,
            Field(description="Restrict to descendants of these IDs."),
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Replace non-standard hits with Maps to targets.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
        include_synonyms: Annotated[
            bool, Field(description="Also match synonyms.")
        ] = False,
        normalization_profile: Annotated[
            NormalizationProfile,
            Field(description="Normalization profile; default verbatim."),
        ] = NormalizationProfile.VERBATIM,
        remove_stop_phrases: Annotated[
            bool, Field(description="Strip common stop phrases before matching.")
        ] = True,
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 25,
        allow_unindexed_scan: Annotated[
            bool,
            Field(
                description="Allow a slow unscoped scan when no normalized index exists."
            ),
        ] = False,
    ) -> dict[str, Any]:
        """Confirm a near-exact label when literal exact search misses punctuation or spacing.

        Use a scope if no normalized index is available. Up to 50 results.
        If cut to fit, see truncation.
        With standard_only, vocabulary_id filters sources before mapping."""
        try:
            result = mapping_service.concept_search_normalized(
                query,
                domain=domain_id,
                vocabulary_id=vocabulary_id,
                parent_ids=parent_ids,
                standard_only=standard_only,
                active_only=active_only,
                include_synonyms=include_synonyms,
                normalization_profile=normalization_profile,
                remove_stop_phrases=remove_stop_phrases,
                limit=limit,
                allow_unindexed_scan=allow_unindexed_scan,
            )
        except ValueError as exc:
            raise GroundworkersError("INVALID_INPUT", str(exc), target="query") from exc
        return fit_search_reply(result, "results")

    @server.tool(
        "concept_candidate_bundle",
        toolsets=(
            Toolset.MAPPING,
            Toolset.SEARCH,
        ),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=CandidateBundleReply,
    )
    async def concept_candidate_bundle(
        query: Annotated[str, Field(description="The source term text, as written.")],
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Restrict to one exact vocabulary_id.")
        ] = None,
        standard_only: Annotated[
            bool,
            Field(description="Replace non-standard hits with Maps to targets."),
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired (invalid) concepts. Default true.")
        ] = True,
        include_synonyms: Annotated[
            bool, Field(description="Also match concept synonyms.")
        ] = True,
        include_normalized: Annotated[
            bool, Field(description="Run the normalized channel.")
        ] = True,
        include_fulltext: Annotated[
            bool, Field(description="Run the full-text channel.")
        ] = True,
        include_embedding: Annotated[
            bool, Field(description="Run the embedding channel.")
        ] = True,
        include_standard_mappings: Annotated[
            bool,
            Field(description="Attach each candidate's Maps-to standard concept(s)."),
        ] = True,
        include_hierarchy_context: Annotated[
            bool,
            Field(
                description="Attach ancestors to the first five candidates (larger output)."
            ),
        ] = False,
        include_relationship_summary: Annotated[
            bool,
            Field(
                description="Attach a relationship summary to the first five candidates (larger output)."
            ),
        ] = False,
        parent_ids: Annotated[
            list[PositiveConceptId] | None,
            Field(description="Restrict to descendants of these IDs."),
        ] = None,
        per_channel_limit: Annotated[
            int,
            Field(
                ge=1, le=MAX_CANDIDATES_PER_CHANNEL, description="Maximum per channel."
            ),
        ] = 10,
        overall_limit: Annotated[
            int,
            Field(ge=1, le=100, description="Maximum candidates in the merged list."),
        ] = 30,
    ) -> dict[str, Any]:
        """Gather broader candidates than concept_ground by combining all search channels.

        retrieved_by identifies the source channels. Verify candidates and ancestry before
        choosing. Up to 20 per channel and 100 merged. If cut to fit, see truncation.
        Compare the embedding channel's returned with requested before treating a short list as evidence that nothing fits.
        With standard_only, vocabulary_id filters sources before mapping.
        """
        # Keep channel results in the service response for in-process and REST callers.
        # Only the MCP boundary below replaces them with availability and counts.
        if not query.strip():
            raise GroundworkersError(
                "INVALID_INPUT", "query must be non-empty.", target="query"
            )
        result = await mapping_service.async_concept_candidate_bundle(
            query,
            domain=domain_id,
            vocabulary_id=vocabulary_id,
            standard_only=standard_only,
            active_only=active_only,
            include_synonyms=include_synonyms,
            include_normalized=include_normalized,
            include_fulltext=include_fulltext,
            include_embedding=include_embedding,
            include_standard_mappings=include_standard_mappings,
            include_hierarchy_context=include_hierarchy_context,
            include_relationship_summary=include_relationship_summary,
            parent_ids=parent_ids,
            per_channel_limit=per_channel_limit,
            overall_limit=overall_limit,
        )
        response = {
            **result,
            "channels": {
                name: (
                    {
                        key: channel[key]
                        for key in (
                            "available",
                            "requested",
                            "returned",
                        )
                        if key in channel
                    }
                    if name == "embedding"
                    else {
                        "available": channel["available"],
                        "count": len(channel["results"]),
                    }
                )
                for name, channel in result["channels"].items()
            },
        }
        return fit_search_reply(response, "standardized_candidates", "candidate_union")

    @server.tool(
        "concept_shared_standard_ancestor",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        effect_class="read",
        result_model=SharedAncestorReply,
    )
    def concept_shared_standard_ancestor(
        concept_ids: Annotated[
            ConceptIds,
            Field(description="2-200 IDs from one domain, at least two distinct."),
        ],
        max_depth: Annotated[
            AncestorDepth, Field(description="Maximum stored separation, 0-20.")
        ] = 5,
        concept_class_ids: Annotated[
            ConstraintIds | None, Field(description="Exact concept class IDs.")
        ] = None,
        vocabulary_ids: Annotated[
            ConstraintIds | None, Field(description="Exact vocabulary IDs.")
        ] = None,
        limit: Annotated[
            AncestorLimit, Field(description="Up to 50 common ancestors per page.")
        ] = 10,
        offset: Annotated[
            AncestorOffset, Field(description="Number of common ancestors to skip.")
        ] = 0,
    ) -> dict[str, Any]:
        """Find a shared active standard ancestor for alternatives to the same source.

        Exclude separate ingredients from a combination. Distinct zero-distance ancestors count,
        including each seed itself. A distance tie is ambiguous. Page size does not affect
        selection. When cut to fit, see truncation.
        """
        try:
            result = mapping_service.concept_shared_standard_ancestor(
                concept_ids,
                max_depth=max_depth,
                concept_class_ids=concept_class_ids,
                vocabulary_ids=vocabulary_ids,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise GroundworkersError(
                "INVALID_INPUT", str(exc), target=_invalid_field(exc, "concept_ids")
            ) from exc
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code, exc.message, target=exc.target or "concept_ids", hint=exc.hint
            ) from exc
        return _fit_shared_ancestor(result)

    @server.tool(
        "concept_nearest_standard_ancestor",
        toolsets=(Toolset.MAPPING,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        effect_class="read",
        result_model=NearestAncestorReply,
    )
    async def concept_nearest_standard_ancestor(
        query: Annotated[
            str | None, Field(description="Free text, or supply concept_id.")
        ] = None,
        concept_id: Annotated[
            PositiveConceptId | None, Field(description="Seed ID, or supply query.")
        ] = None,
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Vocabulary ID of query-mode seeds.")
        ] = None,
        parent_ids: Annotated[
            list[PositiveConceptId] | None,
            Field(description="Ancestor IDs of query-mode seeds."),
        ] = None,
        max_depth: Annotated[
            AncestorDepth, Field(description="Maximum stored separation, 0-20.")
        ] = 5,
        candidate_limit: Annotated[
            int, Field(ge=1, le=20, description="Up to 20 query-mode seeds.")
        ] = 10,
    ) -> dict[str, Any]:
        """Find the nearest broader standard concept when no equally precise target fits.

        Query mode uses the first grounded seed. Equal-distance ties are ambiguous.
        When cut to fit, see truncation.
        """
        try:
            result = await mapping_service.async_concept_nearest_standard_ancestor(
                query=query,
                concept_id=concept_id,
                domain_id=domain_id,
                vocabulary_id=vocabulary_id,
                parent_ids=parent_ids,
                max_depth=max_depth,
                candidate_limit=candidate_limit,
            )
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code,
                exc.message,
                target=exc.target or ("query" if query is not None else "concept_id"),
                hint=exc.hint,
            ) from exc
        return fit_search_reply(
            result, "path_to_parent", "alternative_parents", "seed_candidates"
        )

    @server.tool(
        "concept_mapping_context",
        toolsets=(Toolset.MAPPING,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        effect_class="read",
        result_model=MappingContextReply,
    )
    def concept_mapping_context(
        concept_id: Annotated[
            PositiveConceptId, Field(description="The candidate to review.")
        ],
        include_standard_mapping: Annotated[
            bool, Field(description="Include its Maps-to target.")
        ] = True,
        include_ancestors: Annotated[
            bool, Field(description="Include broader concepts.")
        ] = True,
        include_descendants: Annotated[
            bool, Field(description="Include more specific concepts (default false).")
        ] = False,
        include_relationship_summary: Annotated[
            bool, Field(description="Include counts of relationship types.")
        ] = True,
        include_neighbors: Annotated[
            bool, Field(description="Include graph neighbours.")
        ] = True,
        include_embedding_neighbors: Annotated[
            bool, Field(description="Include nearest concepts by embedding.")
        ] = False,
        ancestor_limit: Annotated[
            AncestorLimit, Field(description="Maximum ancestors.")
        ] = 5,
        ancestor_max_depth: Annotated[
            AncestorDepth, Field(description="Maximum ancestor separation.")
        ] = 5,
        descendant_limit: Annotated[
            DescendantLimit, Field(description="Maximum descendants.")
        ] = 10,
        neighbor_limit: Annotated[
            NeighborLimit, Field(description="Maximum neighbours.")
        ] = 15,
        embedding_neighbor_limit: Annotated[
            EmbeddingNeighborLimit, Field(description="Maximum embedding neighbours.")
        ] = 10,
    ) -> dict[str, Any]:
        """Review one candidate's mappings and hierarchy before choosing it.

        Include the sections needed. Max rows: ancestors 50, descendants 10, neighbors 100,
        embedding neighbors 20. When cut to fit, see truncation and section warnings.
        """
        try:
            context = mapping_service.concept_mapping_context(
                concept_id,
                include_standard_mapping=include_standard_mapping,
                include_ancestors=include_ancestors,
                include_descendants=include_descendants,
                include_relationship_summary=include_relationship_summary,
                include_neighbors=include_neighbors,
                include_embedding_neighbors=include_embedding_neighbors,
                ancestor_limit=ancestor_limit,
                ancestor_max_depth=ancestor_max_depth,
                descendant_limit=descendant_limit,
                neighbor_limit=neighbor_limit,
                embedding_neighbor_limit=embedding_neighbor_limit,
            )
            return _fit_mapping_context({"status": "ok", **context})
        except ValueError as exc:
            raise GroundworkersError(
                "INVALID_INPUT", str(exc), target="concept_id"
            ) from exc
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code, exc.message, target=exc.target or "concept_id", hint=exc.hint
            ) from exc

    @server.tool(
        "concept_map_to_value",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="point",
        data_class="vocabulary",
        effect_class="read",
        result_model=MapToValueReply,
    )
    def concept_map_to_value(
        vocabulary_id: Annotated[
            str, Field(min_length=1, description="Exact source vocabulary ID.")
        ],
        concept_code: Annotated[
            str, Field(min_length=1, description="Source concept code.")
        ],
    ) -> dict[str, Any]:
        """Look up value or unit mappings for a source code when those are the targets you need.

        When cut to fit, see truncation.
        """
        if not vocabulary_id.strip():
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply a non-empty vocabulary ID.",
                target="vocabulary_id",
            )
        if not concept_code.strip():
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply a non-empty concept code.",
                target="concept_code",
            )
        try:
            result = mapping_service.concept_map_to_value(vocabulary_id, concept_code)
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code,
                exc.message,
                target=exc.target or "concept_code",
                hint=exc.hint,
            ) from exc
        result["status"] = "ok" if result["maps_to_value"] else "no_match"
        return fit_search_reply(result, "maps_to_value")

    @server.tool(
        "concept_resolve_mapping_expression",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        effect_class="read",
        result_model=MappingExpressionReply,
    )
    def concept_resolve_mapping_expression(
        items: Annotated[
            list[MappingExpressionItem],
            Field(
                min_length=1,
                max_length=100,
                description="Up to 100 ordered expression items.",
            ),
        ],
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        resolve_to_standard: Annotated[
            bool, Field(description="Use Maps to targets when available.")
        ] = True,
    ) -> dict[str, Any]:
        """Resolve a concept set with descendant and mapped expansion and exclusions.

        Members are (expanded included - expanded excluded) plus every listed included concept,
        so an exclusion never removes a concept listed itself (ATLAS removes it). Counts are
        exact; a broad set lists only its first concepts by ID (see truncation).
        """
        try:
            response = mapping_service.concept_resolve_mapping_expression(
                items, domain_id=domain_id, resolve_to_standard=resolve_to_standard
            )
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code, exc.message, target=exc.target or "items", hint=exc.hint
            ) from exc
        return _fit_expression(response)

    @server.tool(
        "mapping_evaluate_candidates",
        toolsets=(Toolset.OFFLINE,),
        required_backends=(),
        cost_class="neighbourhood",
        data_class="vocabulary-derived",
    )
    def mapping_evaluate_candidates(
        predicted_mappings: Annotated[
            list[dict[str, Any]],
            Field(
                description="Rows with source_key (or source_id or source_term), predicted_standard_concept_ids as a ranked list, optional domain_id."
            ),
        ],
        reference_mappings: Annotated[
            list[dict[str, Any]],
            Field(
                description="Rows with source_key (or source_id or source_term), reference_standard_concept_id (required), optional domain_id."
            ),
        ],
        match_mode: str = "standard_concept_id",
        top_k: Annotated[
            int | None,
            Field(
                description="Count a match within the first top_k predictions; omit to use all."
            ),
        ] = None,
        group_by_domain: bool = True,
    ) -> dict[str, Any]:
        """Score predicted mappings against reference mappings: accuracy (the reference standard
        concept_id is among the first top_k predictions), coverage and agreement cases,
        optionally by domain. An evaluation utility; concept_ids are not checked against the
        vocabulary."""
        try:
            return mapping_service.mapping_evaluate_candidates(
                predicted_mappings,
                reference_mappings,
                match_mode=match_mode,
                top_k=top_k,
                group_by_domain=group_by_domain,
            )
        except ValueError as exc:
            return {"error": True, "code": "INVALID_INPUT", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()
