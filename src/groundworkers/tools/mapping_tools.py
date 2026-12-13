from __future__ import annotations

from functools import partial
from typing import Annotated, Any

from pydantic import Field

from groundworkers.base.ancestry import (
    AncestorDepth,
    AncestorLimit,
    AncestorOffset,
    ConceptIds,
    ConstraintIds,
    PositiveConceptId,
    SharedAncestorResponse,
    validate_ancestor_depth,
)
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import (
    DescendantLimit,
    EmbeddingNeighborLimit,
    NeighborLimit,
    ResultLimit,
)
from groundworkers.base.replies import ToolReply, fit_search_reply
from groundworkers.base.results import TOOL_RESPONSE_BUDGET_BYTES, trim_response_lists
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.base.sql import NormalizationProfile
from groundworkers.services import MappingService
from groundworkers.services.mapping import MAX_CANDIDATES_PER_CHANNEL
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
                            "dropped_not_in_vocabulary",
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
        result_model=SharedAncestorResponse,
    )
    def concept_shared_standard_ancestor(
        concept_ids: ConceptIds,
        max_depth: AncestorDepth = 5,
        concept_class_ids: ConstraintIds | None = None,
        vocabulary_ids: ConstraintIds | None = None,
        limit: AncestorLimit = 10,
        offset: AncestorOffset = 0,
    ) -> dict[str, Any]:
        """Find common active standard ancestors of alternative candidates for one source.

        Supply 2..200 positive concept IDs in the same domain (at least two distinct).
        Class/vocabulary filters apply before selection; null means unrestricted;
        empty or unknown filters are invalid. Exact vocabulary IDs are required:
        RxNorm does not include RxNorm Extension. Use system_vocabulary_catalogue
        to discover available identifiers.

        max_depth=0..20 measures stored minimum separation, not parent hops.
        Distinct zero-distance ancestors count, and each seed counts as itself.
        Returns selected, ambiguous, no_match or incompatible_inputs. found means
        a unique selection, not simply the existence of common ancestry.
        limit/offset page the complete common set and never change selection.

        A shared ancestor is a generalization, not proof of equivalence or clinical
        correctness. Do not merge separate combination-drug ingredients with this
        operation. Deterministic for a fixed vocabulary; no LLM/embeddings required.
        """
        result = mapping_service.concept_shared_standard_ancestor(
            concept_ids,
            max_depth=max_depth,
            concept_class_ids=concept_class_ids,
            vocabulary_ids=vocabulary_ids,
            limit=limit,
            offset=offset,
        )
        # Registration advertises and validates the typed envelope after guarding.
        return {"data": result}

    @server.tool(
        "concept_nearest_standard_ancestor",
        toolsets=(Toolset.MAPPING,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    async def concept_nearest_standard_ancestor(
        query: Annotated[
            str | None,
            Field(description="Free text to ground first (use this or concept_id)."),
        ] = None,
        concept_id: Annotated[
            int | None, Field(description="Start concept (use this or query).")
        ] = None,
        domain: Annotated[
            str | None, Field(description="OMOP domain_id filter.")
        ] = None,
        vocabulary_id: Annotated[
            str | None,
            Field(
                description="Restrict grounded seeds in query mode to one exact vocabulary_id."
            ),
        ] = None,
        parent_ids: Annotated[
            list[int] | None,
            Field(
                description="Keep grounded seeds below these IDs in stored ancestry; distinct zero-separation links count."
            ),
        ] = None,
        max_depth: Annotated[
            AncestorDepth, Field(description="Maximum stored separation, 0-20.")
        ] = 5,
        candidate_limit: Annotated[
            int,
            Field(
                ge=1,
                le=20,
                description="Maximum grounded seeds retrieved in query mode.",
            ),
        ] = 10,
    ) -> dict[str, Any]:
        """When no standard concept matches the source at its precision, find the closest broader
        standard concept, from a concept_id or a free-text query. Equally near candidates are
        reported as ambiguous."""
        # Stored separation includes zero-distance ancestry. Query mode uses the
        # first ranked seed; Maps-to fallback is reported separately from ancestry.
        safe_depth = validate_ancestor_depth(max_depth)
        try:
            return await mapping_service.async_concept_nearest_standard_ancestor(
                query=query,
                concept_id=concept_id,
                domain=domain,
                vocabulary_id=vocabulary_id,
                parent_ids=parent_ids,
                max_depth=safe_depth,
                candidate_limit=candidate_limit,
            )
        except ValueError as exc:
            return {"error": True, "code": "INVALID_INPUT", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_mapping_context",
        toolsets=(Toolset.MAPPING,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_mapping_context(
        concept_id: Annotated[int, Field(description="The candidate to review.")],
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
        """One-call review of a candidate before committing to it: standard mapping, ancestors,
        relationship summary and graph neighbours. Set include_descendants=true to also list
        more specific concepts."""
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
            return _fit_mapping_context(context)
        except ValueError as exc:
            return {"error": True, "code": "INVALID_INPUT", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_map_to_value",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="point",
        data_class="vocabulary",
    )
    def concept_map_to_value(vocabulary_id: str, concept_code: str) -> dict[str, Any]:
        """Return "Maps to value" target concepts for a given vocabulary/code pair."""
        try:
            return mapping_service.concept_map_to_value(vocabulary_id, concept_code)
        except ValueError as exc:
            return {"error": True, "code": "INVALID_INPUT", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_resolve_mapping_expression",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_resolve_mapping_expression(
        items: list[dict[str, Any]],
        domain: str | None = None,
        deduplicate: bool = True,
        resolve_to_standard: bool = True,
    ) -> dict[str, Any]:
        """Resolve a structured mapping expression to standard OMOP concepts.

        Each item must specify a concept_id and can set include_descendants or exclude.
        Resolves each to its standard equivalent(s) by default and can deduplicate the
        combined result set.
        """
        try:
            return mapping_service.concept_resolve_mapping_expression(
                items,
                domain=domain,
                deduplicate=deduplicate,
                resolve_to_standard=resolve_to_standard,
            )
        except ValueError as exc:
            return {"error": True, "code": "INVALID_INPUT", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()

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
