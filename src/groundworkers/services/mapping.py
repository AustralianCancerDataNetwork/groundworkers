from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from groundworkers.adapters.omop_emb import CandidateSearchLimits, OmopEmbAdapter
from groundworkers.base.ancestry import (
    PositiveConceptId,
    SharedAncestorRequest,
    validate_ancestor_depth,
)
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.concept_payload import project_payload
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import (
    validate_mapping_context_limits,
)
from groundworkers.base.relationships import MAPS_TO_IDS
from groundworkers.base.replies import describe_truncation
from groundworkers.base.results import embedding_result_count
from groundworkers.base.sql import NormalizationProfile
from groundworkers.base.workers import run_blocking
from groundworkers.services.ancestry import (
    ancestor_path_evidence,
    resolve_nearest_target,
    resolve_shared_ancestor,
)
from groundworkers.services.graph import GraphService
from groundworkers.services.grounding import ConceptGroundingService
from groundworkers.services.relationship_neighborhood import RelationshipTraversal
from groundworkers.services.vocab import (
    ConceptMappingResult,
    VocabService,
    normalize_text_for_matching,
    serialise_concept_match,
    serialise_related_concept_mapping,
    serialise_standard_mapping,
)

MAX_CANDIDATES_PER_CHANNEL = 20
MAX_CANDIDATE_UNION = 100
#: Rows fetched per concept list of a resolved expression; totals stay exact.
EXPRESSION_ROW_LIMIT = 1000
EMBEDDING_CANDIDATE_WINDOW = 25
EMBEDDING_PARENT_CANDIDATE_WINDOW = 100
# Allow multiple relationship types per node while bounding each seed's edge payload.
RELATIONSHIP_EDGES_PER_NODE = 5
_SYNC_EMBEDDING = object()
_SYNC_GROUNDING = object()


class MappingExpressionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: PositiveConceptId
    include_descendants: bool = Field(
        default=False, description="Include all stored descendants."
    )
    exclude: bool = Field(default=False, description="Subtract the expanded item.")


def _bundle_embedding_limit(
    per_channel_limit: int, standard_only: bool, parent_ids: Sequence[int] | None
) -> int | CandidateSearchLimits:
    if parent_ids:
        # Use one ranked window so ancestry is checked after any Maps-to resolution.
        return EMBEDDING_PARENT_CANDIDATE_WINDOW
    if standard_only:
        return CandidateSearchLimits(EMBEDDING_CANDIDATE_WINDOW, per_channel_limit)
    return per_channel_limit


def _retain_concept_ids(
    rows: list[dict[str, Any]], concept_ids: set[int]
) -> list[dict[str, Any]]:
    return [row for row in rows if row["concept_id"] in concept_ids]


def _describe_bundle_embedding(
    channel: dict[str, Any], warnings: list[str], limit: int, *, parent_scoped: bool
) -> None:
    available = channel["available"]
    returned = len(channel["results"])
    channel.update(
        embedding_result_count(
            limit,
            returned,
            warnings if available and not parent_scoped else None,
            label="Embedding channel",
            dropped_not_in_vocabulary=channel.pop("dropped_not_in_vocabulary", 0),
        )
    )
    if not parent_scoped or not available:
        return
    channel["retrieval_notes"].append(
        "Filtered to descendants of parent_ids within the "
        f"{EMBEDDING_PARENT_CANDIDATE_WINDOW} nearest neighbours."
    )
    if returned < limit:
        warnings.append(
            f"Embedding channel returned {returned} of {limit} requested results "
            "under parent_ids. Try lexical search or a broader parent."
        )


def postfilter_standard_candidates(
    vocab: VocabService,
    groups: Sequence[tuple[str | None, list[dict[str, Any]]]],
    *,
    domain: str | None,
    active_only: bool,
) -> tuple[list[tuple[list[dict[str, Any]], str | None]], list[ConceptMappingResult]]:
    """Resolve each ranked group, looking up its sources alongside all other groups."""
    source_ids = list(
        dict.fromkeys(
            row["concept_id"]
            for _, rows in groups
            for row in rows
            if not row.get("standard_concept", row.get("is_standard"))
        )
    )
    mappings = vocab.navigate_to_standard(source_ids) if source_ids else []
    targets = {
        mapping.source_concept_id: [
            target.concept
            for target in mapping.targets
            if target.relationship_id in MAPS_TO_IDS
            and (not active_only or target.concept.get("is_active") is not False)
        ]
        for mapping in mappings
    }
    return [
        _merge_standard_candidates(rows, targets, domain, channel)
        for channel, rows in groups
    ], [
        replace(
            mapping,
            targets=[
                target
                for target in mapping.targets
                if target.concept in targets[mapping.source_concept_id]
                and (not domain or target.concept.get("domain_id") == domain)
            ],
        )
        for mapping in mappings
    ]


def _merge_standard_candidates(
    rows: list[dict[str, Any]],
    targets: dict[int, list[dict[str, Any]]],
    domain: str | None,
    channel: str | None,
) -> tuple[list[dict[str, Any]], str | None]:
    candidates: dict[int, dict[str, Any]] = {}
    outside: dict[int, str] = {}
    for row in rows:
        source_id = row["concept_id"]
        source_channels = [channel] if channel is not None else row["retrieved_by"]
        if row.get("standard_concept", row.get("is_standard")):
            if domain and row.get("domain_id") != domain:
                continue
            direct = row.copy()
            direct.pop("mapped_standard_concepts", None)
            candidate = candidates.setdefault(source_id, direct)
            if candidate is not direct and "reached_via" in candidate:
                _add_mapping_channels(candidate, source_channels)
            continue

        source = {
            key: row.get(key) for key in ("concept_id", "concept_name", "vocabulary_id")
        }
        similarity = row.get("similarity", row.get("embedding_similarity"))
        provenance = [{**source, "channel": origin} for origin in source_channels]
        for entry in provenance:
            if entry["channel"] == "embedding" and similarity is not None:
                entry["similarity"] = similarity
        for target in targets.get(source_id, []):
            target_id = target["concept_id"]
            if (
                domain
                and (target.get("domain_id") or "").casefold() != domain.casefold()
            ):
                outside.setdefault(
                    target_id,
                    f"{target['concept_name']} ({target_id}, {target['domain_id']}) via '{source['concept_name']}'",
                )
                continue
            candidate = candidates.setdefault(target_id, target.copy())
            _add_mapping_channels(candidate, source_channels)
            candidate.setdefault("reached_via", []).extend(provenance)

    warning = None
    if outside:
        named = list(outside.values())[:3]
        if len(outside) > 3:
            named.append(f"and {len(outside) - 3} more")
        warning = (
            f"{len(outside)} matched concept(s) map to standard concepts outside the {domain} domain, "
            f"not listed above: {'; '.join(named)}"
        )
    return list(candidates.values()), warning


def map_search_results(
    vocab: VocabService,
    results: list[dict[str, Any]],
    *,
    channel: str,
    domain: str | None,
    active_only: bool,
    parent_ids: list[int] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Map one ranked channel and enforce any ancestry scope on the targets."""
    ((mapped, warning),), _ = postfilter_standard_candidates(
        vocab,
        [(channel, results)],
        domain=vocab.resolve_domain(domain),
        active_only=active_only,
    )
    if parent_ids:
        eligible = vocab.descendant_concept_ids(
            {row["concept_id"] for row in mapped}, parent_ids
        )
        mapped = _retain_concept_ids(mapped, eligible)
    return mapped, warning


def _add_mapping_channels(candidate: dict[str, Any], channels: list[str]) -> None:
    retrieved_by = [
        tag for tag in candidate.get("retrieved_by", []) if tag != "maps_to"
    ]
    candidate["retrieved_by"] = list(
        dict.fromkeys([*retrieved_by, *channels, "maps_to"])
    )


class MappingService:
    """Direct Python API for mapping-oriented vocabulary workflows."""

    def __init__(
        self,
        vocab: VocabService,
        *,
        graph_service: GraphService | None = None,
        emb_adapter: OmopEmbAdapter | None = None,
        grounding_service: ConceptGroundingService | None = None,
    ) -> None:
        self._vocab = vocab
        self._graph = graph_service
        self._emb = emb_adapter
        self._grounding = grounding_service

    def concept_search_normalized(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        parent_ids: list[int] | None = None,
        standard_only: bool = False,
        active_only: bool = True,
        include_synonyms: bool = False,
        normalization_profile: str
        | NormalizationProfile = NormalizationProfile.VERBATIM,
        remove_stop_phrases: bool = True,
        limit: int = 20,
        allow_unindexed_scan: bool = False,
    ) -> dict[str, Any]:
        stripped = query.strip()
        if not stripped:
            raise ValueError("query must be a non-empty string")
        if parent_ids is not None and any(parent_id <= 0 for parent_id in parent_ids):
            raise ValueError("all parent_ids must be positive integers")
        normalized_query, normalization_steps = normalize_text_for_matching(
            query,
            profile=normalization_profile,
            remove_stop_phrases=remove_stop_phrases,
        )
        if not normalized_query:
            raise ValueError(
                "query must contain searchable content after normalization"
            )

        results, plan = self._vocab.search_normalized_with_plan(
            normalized_query,
            domain=domain,
            vocabulary_id=vocabulary_id or None,
            parent_ids=parent_ids,
            **({"map_to_descendants": True} if parent_ids and standard_only else {}),
            standard_only=False,
            active_only=active_only,
            include_synonyms=include_synonyms,
            normalization_profile=normalization_profile,
            remove_stop_phrases=remove_stop_phrases,
            limit=limit + 1,
            allow_unindexed_scan=allow_unindexed_scan,
        )
        serialised = []
        for match in results:
            row = serialise_concept_match(match)
            matched_text = match.matched_synonym or match.concept_name
            matched_text_normalized, _ = normalize_text_for_matching(
                matched_text,
                profile=normalization_profile,
                remove_stop_phrases=remove_stop_phrases,
            )
            row["matched_text"] = matched_text
            row["matched_text_normalized"] = matched_text_normalized
            row["match_mode"] = (
                "synonym_exact_normalized"
                if match.match_source == "synonym"
                else "label_exact_normalized"
            )
            serialised.append(row)
        warning = None
        if standard_only:
            serialised, warning = map_search_results(
                self._vocab,
                serialised,
                channel="normalized",
                domain=domain,
                active_only=active_only,
                parent_ids=parent_ids,
            )
        response = {
            "query": stripped,
            "normalized_query": normalized_query,
            "normalization_profile": normalization_profile,
            "normalization_steps": normalization_steps,
            "plan": plan,
            "results": serialised[:limit],
            "status": "ok" if serialised else "no_match",
        }
        if warning:
            response["warnings"] = [warning]
        if truncation := describe_truncation(
            "limit", returned=len(response["results"]), total=len(serialised)
        ):
            response["truncation"] = truncation.model_dump(exclude_none=True)
        return response

    def _normalized_channel(
        self,
        query: str,
        *,
        domain: str | None,
        vocabulary_id: str | None,
        standard_only: bool,
        active_only: bool,
        parent_ids: list[int] | None,
        map_to_descendants: bool,
        limit: int,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Run normalized search using the same index/scope policy as direct calls."""
        try:
            results, plan = self._vocab.search_normalized_with_plan(
                query,
                domain=domain or None,
                vocabulary_id=vocabulary_id or None,
                standard_only=standard_only,
                active_only=active_only,
                include_synonyms=False,
                parent_ids=parent_ids,
                **({"map_to_descendants": True} if map_to_descendants else {}),
                limit=limit,
            )
        except GroundworkersError as exc:
            note = str(exc)
            if exc.code not in {"INVALID_INPUT", "QUERY_TIMEOUT"}:
                raise
            if exc.code == "INVALID_INPUT":
                return None, f"normalized channel omitted: {note}"
            return (
                {"available": False, "results": [], "retrieval_notes": [note]},
                f"normalized channel timed out: {note}",
            )
        return (
            {
                "available": True,
                "plan": plan,
                "results": [serialise_concept_match(r) for r in results],
                "retrieval_notes": [
                    "deterministic normalized equality over concept labels"
                ],
            },
            None,
        )

    def concept_candidate_bundle(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = True,
        include_synonyms: bool = True,
        include_normalized: bool = True,
        include_fulltext: bool = True,
        include_embedding: bool = True,
        include_standard_mappings: bool = True,
        include_hierarchy_context: bool = False,
        include_relationship_summary: bool = False,
        parent_ids: list[int] | None = None,
        per_channel_limit: int = 10,
        overall_limit: int = 30,
        model_name: str | None = None,
        _embedding_result: dict[str, Any]
        | GroundworkersError
        | object = _SYNC_EMBEDDING,
    ) -> dict[str, Any]:
        stripped = query.strip()
        if not stripped:
            raise ValueError("query must be a non-empty string")
        if parent_ids is not None and any(
            not 1 <= pid <= MAX_OMOP_CONCEPT_ID for pid in parent_ids
        ):
            raise ValueError("all parent_ids must be positive integers")
        if not 1 <= per_channel_limit <= MAX_CANDIDATES_PER_CHANNEL:
            raise ValueError(
                f"per_channel_limit must be between 1 and {MAX_CANDIDATES_PER_CHANNEL}"
            )
        if not 1 <= overall_limit <= MAX_CANDIDATE_UNION:
            raise ValueError(
                f"overall_limit must be between 1 and {MAX_CANDIDATE_UNION}"
            )

        warnings: list[str] = []
        channels: dict[str, dict[str, Any]] = {}
        lexical_limit = (
            min(2 * per_channel_limit, MAX_CANDIDATES_PER_CHANNEL)
            if standard_only
            else per_channel_limit
        )
        embedding_domain = (
            self._vocab.resolve_domain(domain) if domain is not None else None
        )

        exact_results = self._vocab.search_exact(
            query,
            domain=domain or None,
            vocabulary_id=vocabulary_id or None,
            standard_only=False,
            active_only=active_only,
            include_synonyms=include_synonyms,
            parent_ids=parent_ids,
            **({"map_to_descendants": True} if parent_ids and standard_only else {}),
            limit=lexical_limit,
        )
        channels["exact"] = {
            "available": True,
            "results": [serialise_concept_match(r) for r in exact_results],
            "retrieval_notes": [
                "case-insensitive exact match over concept_name and optional synonyms"
            ],
        }

        if include_normalized:
            channel, warning = self._normalized_channel(
                query,
                domain=domain,
                vocabulary_id=vocabulary_id,
                standard_only=False,
                active_only=active_only,
                parent_ids=parent_ids,
                map_to_descendants=bool(parent_ids and standard_only),
                limit=lexical_limit,
            )
            if channel is not None:
                channels["normalized"] = channel
            if warning:
                warnings.append(warning)

        if include_fulltext:
            fts_results, fts_available = self._vocab.search_fulltext(
                query,
                domain=domain or None,
                vocabulary_id=vocabulary_id or None,
                standard_only=False,
                active_only=active_only,
                include_synonyms=include_synonyms,
                parent_ids=parent_ids,
                **(
                    {"map_to_descendants": True} if parent_ids and standard_only else {}
                ),
                limit=lexical_limit,
            )
            channels["fulltext"] = {
                "available": fts_available,
                "results": [serialise_concept_match(r) for r in fts_results],
                "retrieval_notes": ["ranked PostgreSQL full-text retrieval"]
                if fts_available
                else [],
            }
            if not fts_available:
                warnings.append(
                    "full-text sidecar columns unavailable; fulltext channel omitted"
                )

        if include_embedding:
            if self._emb is None:
                channels["embedding"] = {
                    "available": False,
                    "results": [],
                    "retrieval_notes": [],
                }
                warnings.append(
                    "embedding adapter not configured; embedding channel omitted"
                )
            else:
                try:
                    if _embedding_result is _SYNC_EMBEDDING:
                        embedding_result = self._emb.search(
                            query=query,
                            limit=_bundle_embedding_limit(
                                per_channel_limit, standard_only, parent_ids
                            ),
                            domain=embedding_domain,
                            vocabulary=vocabulary_id,
                            standard_only=standard_only and not parent_ids,
                            active_only=active_only,
                            model_name=model_name,
                        )
                    elif isinstance(_embedding_result, GroundworkersError):
                        raise _embedding_result
                    else:
                        assert isinstance(_embedding_result, dict)
                        embedding_result = _embedding_result
                    embedding_rows = embedding_result.get("results", [])
                    if parent_ids and not standard_only:
                        eligible_ids = self._vocab.descendant_concept_ids(
                            {row["concept_id"] for row in embedding_rows}, parent_ids
                        )
                        embedding_rows = _retain_concept_ids(
                            embedding_rows, eligible_ids
                        )[:per_channel_limit]
                    channels["embedding"] = {
                        "available": True,
                        "results": embedding_rows,
                        "retrieval_notes": ["semantic retrieval from omop-emb"],
                        "dropped_not_in_vocabulary": embedding_result.get(
                            "dropped_not_in_vocabulary", 0
                        ),
                    }
                except GroundworkersError as exc:
                    channels["embedding"] = {
                        "available": False,
                        "results": [],
                        "retrieval_notes": [],
                    }
                    warnings.append(f"embedding channel unavailable: {exc.message}")

        candidate_union = self._build_candidate_union(channels, None)
        self._backfill_candidate_metadata(candidate_union, warnings)

        standardized_candidates: list[dict[str, Any]] = []
        if standard_only:
            candidate_union, warning, mappings = self._postfilter_bundle(
                candidate_union,
                channels,
                embedding_domain,
                active_only,
                per_channel_limit,
                parent_ids,
            )
            if warning:
                warnings.append(warning)
            if include_standard_mappings:
                standardized_candidates = [
                    serialise_standard_mapping(m) for m in mappings
                ]
        candidate_total = len(candidate_union)
        candidate_union = candidate_union[:overall_limit]
        if not standard_only and include_standard_mappings:
            standardized_candidates = self._annotate_standard_mappings(candidate_union)

        if (embedding := channels.get("embedding")) is not None:
            _describe_bundle_embedding(
                embedding, warnings, per_channel_limit, parent_scoped=bool(parent_ids)
            )

        if include_hierarchy_context and self._graph is not None:
            for row in candidate_union[: min(5, len(candidate_union))]:
                try:
                    ancestors = self._graph.get_ancestors(row["concept_id"], 2)
                    row["ancestor_preview"] = ancestors[:3]
                    row["ancestor_preview_scope"] = {
                        "max_depth": 2,
                        "limit": 3,
                        "total": len(ancestors),
                        "truncated": len(ancestors) > 3,
                        "distance_metric": "min_levels_of_separation",
                    }
                except GroundworkersError as exc:
                    row["ancestor_preview"] = []
                    row["ancestor_preview_error"] = exc.to_dict()
        elif include_hierarchy_context:
            warnings.append("graph service unavailable; hierarchy context omitted")

        if include_relationship_summary and self._graph is not None:
            for row in candidate_union[: min(5, len(candidate_union))]:
                try:
                    edges = self._graph.get_edges(row["concept_id"], limit=None)
                    row["relationship_summary"] = self._summarise_edges(edges)
                except Exception:
                    row["relationship_summary"] = {}
        elif include_relationship_summary:
            warnings.append("graph service unavailable; relationship summary omitted")

        response = {
            "query": stripped,
            "constraints": {
                "domain_id": embedding_domain,
                "vocabulary_id": vocabulary_id,
                "standard_only": standard_only,
                "active_only": active_only,
                "parent_ids": parent_ids,
            },
            "channels": channels,
            "standardized_candidates": standardized_candidates,
            "candidate_union": candidate_union,
            "warnings": warnings,
            "status": "ok" if candidate_union else "no_match",
        }
        if truncation := describe_truncation(
            "limit", returned=len(candidate_union), total=candidate_total
        ):
            response["truncation"] = truncation.model_dump(exclude_none=True)
        return response

    async def async_concept_candidate_bundle(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = True,
        include_synonyms: bool = True,
        include_normalized: bool = True,
        include_fulltext: bool = True,
        include_embedding: bool = True,
        include_standard_mappings: bool = True,
        include_hierarchy_context: bool = False,
        include_relationship_summary: bool = False,
        parent_ids: list[int] | None = None,
        per_channel_limit: int = 10,
        overall_limit: int = 30,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Build a candidate bundle with native async query encoding."""

        embedding_result: dict[str, Any] | GroundworkersError | object = _SYNC_EMBEDDING
        if include_embedding and self._emb is not None:
            try:
                embedding_result = await self._emb.async_search(
                    query=query,
                    limit=_bundle_embedding_limit(
                        per_channel_limit, standard_only, parent_ids
                    ),
                    domain=await run_blocking(self._vocab.resolve_domain, domain)
                    if domain is not None
                    else None,
                    vocabulary=vocabulary_id,
                    standard_only=standard_only and not parent_ids,
                    active_only=active_only,
                    model_name=model_name,
                )
            except GroundworkersError as exc:
                embedding_result = exc
        return await run_blocking(
            self.concept_candidate_bundle,
            query,
            domain=domain,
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
            model_name=model_name,
            _embedding_result=embedding_result,
        )

    def _postfilter_bundle(
        self,
        candidate_union: list[dict[str, Any]],
        channels: dict[str, dict[str, Any]],
        domain: str | None,
        active_only: bool,
        per_channel_limit: int,
        parent_ids: list[int] | None,
    ) -> tuple[list[dict[str, Any]], str | None, list[ConceptMappingResult]]:
        groups, mappings = postfilter_standard_candidates(
            self._vocab,
            [
                (None, candidate_union),
                *((name, channel["results"]) for name, channel in channels.items()),
            ],
            domain=domain,
            active_only=active_only,
        )
        if parent_ids:
            eligible_ids = self._vocab.descendant_concept_ids(
                {row["concept_id"] for rows, _ in groups for row in rows}, parent_ids
            )
            groups = [
                (_retain_concept_ids(rows, eligible_ids), warning)
                for rows, warning in groups
            ]
            scoped_mappings = []
            for mapping in mappings:
                targets = [
                    target
                    for target in mapping.targets
                    if target.concept["concept_id"] in eligible_ids
                ]
                if targets:
                    scoped_mappings.append(replace(mapping, targets=targets))
            mappings = scoped_mappings
        (rows, warning), *filtered_channels = groups
        union_source_ids = {
            row["concept_id"]
            for row in candidate_union
            if not row.get("standard_concept")
        }
        for channel, (channel_rows, _) in zip(
            channels.values(), filtered_channels, strict=True
        ):
            channel["results"] = channel_rows[:per_channel_limit]
        if parent_ids:
            rows = _retain_concept_ids(
                rows,
                {
                    row["concept_id"]
                    for channel in channels.values()
                    for row in channel["results"]
                },
            )
        return (
            rows,
            warning,
            [m for m in mappings if m.source_concept_id in union_source_ids],
        )

    def _annotate_standard_mappings(
        self, candidate_union: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        concept_ids = [
            row["concept_id"]
            for row in candidate_union
            if not row.get("standard_concept")
        ]
        if not concept_ids:
            return []
        mappings = self._vocab.navigate_to_standard(concept_ids)
        standardized_candidates = [serialise_standard_mapping(m) for m in mappings]
        mapping_index = {
            m["source_concept_id"]: m["standard_concepts"]
            for m in standardized_candidates
        }
        for row in candidate_union:
            row["mapped_standard_concepts"] = mapping_index.get(row["concept_id"], [])
        return standardized_candidates

    def concept_nearest_standard_ancestor(
        self,
        *,
        query: str | None = None,
        concept_id: int | None = None,
        domain_id: str | None = None,
        vocabulary_id: str | None = None,
        parent_ids: list[int] | None = None,
        max_depth: int = 5,
        candidate_limit: int = 10,
        _grounded_result: dict[str, Any] | object = _SYNC_GROUNDING,
    ) -> dict[str, Any]:
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "omop_graph backend is not configured"
            )
        max_depth = validate_ancestor_depth(max_depth)
        if concept_id is not None and (
            type(concept_id) is not int or not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID
        ):
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply a positive OMOP concept ID.",
                target="concept_id",
            )
        if (query is None) == (concept_id is None):
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply exactly one of query or concept_id.",
                target="query",
                hint="Omit query when supplying a concept ID.",
            )

        if query is not None:
            if self._grounding is None:
                raise GroundworkersError(
                    "BACKEND_UNAVAIL", "grounding service is not configured"
                )
            if _grounded_result is _SYNC_GROUNDING:
                grounded = self._grounding.ground(
                    query.strip(),
                    limit=candidate_limit,
                    domain=domain_id,
                    vocabulary_id=vocabulary_id or None,
                    parent_ids=tuple(parent_ids) if parent_ids else None,
                )
            else:
                assert isinstance(_grounded_result, dict)
                grounded = _grounded_result
            results = grounded["results"]
            if not results:
                return {
                    "query": query.strip(),
                    "status": "no_match",
                    "seed_selection_policy": "rank_1_grounded_candidate",
                    "seed_candidates": [],
                    "selected_parent": None,
                    "selection_reason": "no_candidates",
                    "alternative_parents": [],
                    "warnings": [],
                }
            seed = results[0]
            seed_concept = self._graph.get_concept(seed["concept_id"])
            if seed_concept is None:
                raise GroundworkersError(
                    "NOT_FOUND", f"Concept {seed['concept_id']} was not found"
                )
            seed_is_standard = seed_concept is not None and seed_concept.get(
                "standard_concept"
            )
            selection_reason = (
                "exact_standard_match"
                if seed.get("match_kind") == "EXACT" and seed_is_standard
                else "nearest_standard_ancestor"
            )
        else:
            assert concept_id is not None
            seed_concept = self._graph.get_concept(concept_id)
            if seed_concept is None:
                raise GroundworkersError(
                    "NOT_FOUND",
                    f"Concept {concept_id} was not found.",
                    target="concept_id",
                )
            seed = {
                "concept_id": concept_id,
                "concept_name": seed_concept["concept_name"],
                "match_kind": "DIRECT",
            }
            selection_reason = "direct_concept_input"

        domain = (
            self._vocab.resolve_domain(domain_id) if domain_id is not None else None
        )
        decision = resolve_nearest_target(
            self._graph, seed_concept, max_depth, selection_reason, domain_id=domain
        )
        path = ancestor_path_evidence(self._graph, seed_concept, decision, max_depth)
        warnings = decision.warnings + path.pop("warnings")
        return {
            "query": query.strip() if query is not None else None,
            "concept_id": concept_id,
            "status": decision.status,
            "nearest_candidate_count": decision.nearest_count,
            "seed_selection_policy": "rank_1_grounded_candidate"
            if query is not None
            else "explicit_concept_id",
            "seed_candidates": results if query is not None else [seed],
            "ancestry_source": "concept_ancestor",
            "distance_metric": "min_levels_of_separation",
            "max_depth": max_depth,
            "evidence_route": decision.evidence_route,
            "selected_parent": decision.selected,
            "selection_reason": decision.reason,
            "alternative_parents": decision.alternatives,
            "warnings": warnings,
            **path,
        }

    def concept_shared_standard_ancestor(
        self,
        concept_ids: list[int],
        *,
        max_depth: int = 5,
        concept_class_ids: list[str] | None = None,
        vocabulary_ids: list[str] | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Select over complete stored ancestry; pagination never affects selection."""
        request = SharedAncestorRequest(
            concept_ids=concept_ids,
            max_depth=max_depth,
            concept_class_ids=concept_class_ids,
            vocabulary_ids=vocabulary_ids,
            limit=limit,
            offset=offset,
        )
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "omop_graph backend is not configured"
            )
        return resolve_shared_ancestor(self._graph, request)

    def concept_relationship_neighborhood(
        self,
        concept_ids: list[int],
        *,
        relationship_ids: list[str],
        max_depth: int = 3,
        max_nodes: int = 200,
    ) -> dict[str, Any]:
        """Return reached nodes and edges over bounded active relationship traversals."""
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "omop_graph backend is not configured"
            )
        seeds = list(dict.fromkeys(concept_ids))
        if (
            not seeds
            or len(seeds) > 50
            or any(
                type(concept_id) is not int
                or not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID
                for concept_id in seeds
            )
        ):
            raise ValueError("concept_ids must contain 1..50 positive concept IDs")
        relationships = {value.strip() for value in relationship_ids if value.strip()}
        if not relationships:
            raise ValueError("relationship_ids must contain non-empty values")

        safe_depth = max(1, min(max_depth, 3))
        safe_nodes = max(10, min(max_nodes, 500))
        traversal = RelationshipTraversal(
            self._graph,
            sorted(relationships),
            safe_depth,
            safe_nodes,
            safe_nodes * RELATIONSHIP_EDGES_PER_NODE,
        )
        walks = {seed: traversal.walk(seed) for seed in seeds}
        reached_by_seed = {seed: walk.depths for seed, walk in walks.items()}
        edges = {
            key: edge for walk in walks.values() for key, edge in walk.edges.items()
        }

        all_ids = tuple(
            sorted({cid for depths in reached_by_seed.values() for cid in depths})
        )
        views = self._graph.concept_views(all_ids, strict=True)
        missing = set(all_ids) - views.keys()
        missing_seeds = sorted(missing.intersection(seeds))
        if missing_seeds:
            raise GroundworkersError(
                "NOT_FOUND", f"Unknown seed concept IDs: {missing_seeds}"
            )
        if missing:
            raise GroundworkersError(
                "QUERY_ERROR", "Relationship traversal metadata is incomplete"
            )
        nodes = [views[concept_id] for concept_id in all_ids]
        return {
            "seed_concept_ids": seeds,
            "reached_by_seed": {
                str(seed): [
                    {"concept_id": concept_id, "depth": depth}
                    for concept_id, depth in sorted(
                        depths.items(), key=lambda item: (item[1], item[0])
                    )
                ]
                for seed, depths in reached_by_seed.items()
            },
            "nodes": nodes,
            "edges": list(edges.values()),
            "truncated_seeds": sorted(
                seed for seed, walk in walks.items() if walk.truncated
            ),
            "max_depth": safe_depth,
            "max_nodes_per_seed": safe_nodes,
            "max_edges_per_seed": traversal.max_edges,
            "returned_edge_count": len(edges),
        }

    async def async_concept_nearest_standard_ancestor(
        self,
        *,
        query: str | None = None,
        concept_id: int | None = None,
        domain_id: str | None = None,
        vocabulary_id: str | None = None,
        parent_ids: list[int] | None = None,
        max_depth: int = 5,
        candidate_limit: int = 10,
    ) -> dict[str, Any]:
        """MCP-facing ancestor lookup with async grounding for text queries."""

        grounded_result: dict[str, Any] | object = _SYNC_GROUNDING
        if query is not None and concept_id is None:
            if self._grounding is None:
                raise GroundworkersError(
                    "BACKEND_UNAVAIL", "grounding service is not configured"
                )
            grounded_result = await self._grounding.async_ground(
                query.strip(),
                limit=candidate_limit,
                domain=domain_id,
                vocabulary_id=vocabulary_id or None,
                parent_ids=tuple(parent_ids) if parent_ids else None,
            )
        return await run_blocking(
            self.concept_nearest_standard_ancestor,
            query=query,
            concept_id=concept_id,
            domain_id=domain_id,
            vocabulary_id=vocabulary_id,
            parent_ids=parent_ids,
            max_depth=max_depth,
            candidate_limit=candidate_limit,
            _grounded_result=grounded_result,
        )

    def concept_mapping_context(
        self,
        concept_id: int,
        *,
        include_standard_mapping: bool = True,
        include_ancestors: bool = True,
        include_descendants: bool = False,
        include_relationship_summary: bool = True,
        include_neighbors: bool = True,
        include_embedding_neighbors: bool = False,
        ancestor_limit: int = 5,
        ancestor_max_depth: int = 5,
        descendant_limit: int = 10,
        neighbor_limit: int = 15,
        embedding_neighbor_limit: int = 10,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        (
            ancestor_limit,
            ancestor_max_depth,
            descendant_limit,
            neighbor_limit,
            embedding_neighbor_limit,
        ) = validate_mapping_context_limits(
            ancestor_limit,
            ancestor_max_depth,
            descendant_limit,
            neighbor_limit,
            embedding_neighbor_limit,
        )
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "omop_graph backend is not configured"
            )
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            raise ValueError("concept_id must be a positive integer")
        concept = self._graph.get_concept(concept_id)
        if concept is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        result: dict[str, Any] = {"concept": concept}

        if include_standard_mapping:
            result["standard_mapping"] = self._graph.map_to_standard(
                concept["vocabulary_id"],
                concept["concept_code"],
            )
        if include_ancestors:
            ancestors = self._graph.get_ancestors(concept_id, ancestor_max_depth)
            result["ancestors"] = ancestors[:ancestor_limit]
            result["ancestor_scope"] = {
                "max_depth": ancestor_max_depth,
                "limit": ancestor_limit,
                "total": len(ancestors),
                "truncated": len(ancestors) > ancestor_limit,
                "distance_metric": "min_levels_of_separation",
                "include_self": False,
            }
        if include_descendants:
            descendant_page = self._graph.get_descendants(
                concept_id, 3, limit=descendant_limit
            )
            result["descendants"] = descendant_page["descendants"]
            result["descendant_scope"] = {
                "max_depth": 3,
                "limit": descendant_limit,
                "total": descendant_page["total"],
                "truncated": descendant_limit < descendant_page["total"],
            }
        if include_relationship_summary:
            result["relationship_summary"] = self._summarise_edges(
                self._graph.get_edges(concept_id, limit=None)
            )
        if include_neighbors:
            neighbors = self._graph.get_neighbors(
                concept_id=concept_id,
                max_depth=2,
                predicate_kinds=None,
                max_nodes=max(10, neighbor_limit),
                include_edges=False,
            )
            result["neighbors"] = neighbors.get("neighbors", [])[:neighbor_limit]
        if include_embedding_neighbors:
            if self._emb is None:
                result["embedding_neighbors"] = []
                result.setdefault("warnings", []).append(
                    "embedding adapter not configured"
                )
            else:
                result["embedding_neighbors"] = self._emb.get_neighbours(
                    concept_id=concept_id,
                    limit=embedding_neighbor_limit,
                    model_name=model_name,
                ).get("results", [])
        return result

    def concept_map_to_value(
        self,
        vocabulary_id: str,
        concept_code: str,
    ) -> dict[str, Any]:
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "omop_graph backend is not configured"
            )
        if not vocabulary_id.strip():
            raise ValueError("vocabulary_id must be a non-empty string")
        if not concept_code.strip():
            raise ValueError("concept_code must be a non-empty string")
        source_list = self._graph.get_concept_by_code(vocabulary_id, concept_code)
        if not source_list:
            raise GroundworkersError(
                "NOT_FOUND", f"Concept {vocabulary_id}:{concept_code} was not found"
            )
        source = source_list[0]
        mappings = self._vocab.navigate_to_value([source["concept_id"]])
        mapping = mappings[0] if mappings else None
        return {
            "source_concept": source,
            "maps_to_value": serialise_related_concept_mapping(mapping)[
                "related_concepts"
            ]
            if mapping
            else [],
        }

    def concept_resolve_mapping_expression(
        self,
        items: list[MappingExpressionItem],
        *,
        domain_id: str | None = None,
        resolve_to_standard: bool = True,
    ) -> dict[str, Any]:
        if self._graph is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "omop_graph backend is not configured",
                target="items",
            )
        domain = (
            self._vocab.resolve_domain(domain_id) if domain_id is not None else None
        )
        included: list[tuple[int, bool]] = []
        excluded: list[tuple[int, bool]] = []
        outcomes: list[dict[str, Any]] = []
        item_bases: list[list[int] | None] = []
        for index, item in enumerate(items):
            concept = self._graph.get_concept(item.concept_id)
            outcome = item.model_dump()
            if concept is None:
                error = GroundworkersError(
                    "NOT_FOUND",
                    f"Concept {item.concept_id} was not found.",
                    target=f"items.{index}.concept_id",
                    hint="Use a concept ID from the loaded vocabulary.",
                )
                outcomes.append(
                    {**outcome, "status": "error", "error": error.to_dict()}
                )
                item_bases.append(None)
                continue
            concepts = [concept]
            if resolve_to_standard and not concept.get("standard_concept"):
                mapped = self._graph.map_to_standard(
                    concept["vocabulary_id"], concept["concept_code"]
                )
                concepts = mapped.get("standard_concepts") or concepts
            bases = [int(base["concept_id"]) for base in concepts]
            target = excluded if item.exclude else included
            target.extend((base, item.include_descendants) for base in bases)
            item_bases.append(bases)
            outcomes.append(outcome)

        members = self._graph.concept_set_members(
            included, excluded, domain_id=domain, limit=EXPRESSION_ROW_LIMIT
        )
        for outcome, bases in zip(outcomes, item_bases, strict=True):
            if bases is not None:
                kept = any(base in members.kept_bases for base in bases)
                outcome["status"] = "ok" if kept else "no_match"

        views = self._graph.concept_views(
            [*members.resolved_ids, *members.excluded_ids], strict=True
        )
        warnings = []
        if members.outside_domain_total:
            names = ", ".join(
                f"{name} ({cid}, {row_domain})"
                for cid, name, row_domain in members.outside_domain
            )
            hidden = members.outside_domain_total - len(members.outside_domain)
            if hidden > 0:
                names += f", and {hidden} more"
            warnings.append(
                f"Concepts outside domain_id {domain} were dropped: {names}."
            )
        status = "ok" if members.resolved_total else "no_match"
        if any(item["status"] == "error" for item in outcomes):
            status = "partial"
        return {
            "status": status,
            "expression_items": outcomes,
            "resolved_concept_ids": members.resolved_ids,
            "resolved_concepts": [
                project_payload(views[cid], detail="flags")
                for cid in members.resolved_ids
                if cid in views
            ],
            "excluded_concepts": [
                project_payload(views[cid], detail="flags")
                for cid in members.excluded_ids
                if cid in views
            ],
            "counts": {
                "resolved": members.resolved_total,
                "excluded": members.excluded_total,
            },
            "warnings": warnings,
        }

    def mapping_evaluate_candidates(
        self,
        predicted_mappings: list[dict[str, Any]],
        reference_mappings: list[dict[str, Any]],
        *,
        match_mode: str = "standard_concept_id",
        top_k: int | None = None,
        group_by_domain: bool = True,
    ) -> dict[str, Any]:
        if match_mode != "standard_concept_id":
            raise ValueError(f"unsupported match_mode: {match_mode}")

        reference_index: dict[str, dict[str, Any]] = {}
        for row in reference_mappings:
            key = self._mapping_source_key(row)
            if key is not None:
                reference_index[key] = row

        agreement_cases: list[dict[str, Any]] = []
        disagreement_cases: list[dict[str, Any]] = []
        extra_prediction_cases: list[dict[str, Any]] = []
        by_domain_counts: dict[str, Counter[str]] = {}

        for pred in predicted_mappings:
            key = self._mapping_source_key(pred)
            if key is None:
                continue
            ref = reference_index.pop(key, None)
            predicted_ids = self._extract_predicted_ids(pred, top_k=top_k)
            if ref is None:
                extra_prediction_cases.append(
                    {"source_key": key, "predicted_concept_ids": predicted_ids}
                )
                continue
            reference_id = int(ref["reference_standard_concept_id"])
            domain_name = str(
                ref.get("domain_id") or pred.get("domain_id") or "UNKNOWN"
            )
            bucket = by_domain_counts.setdefault(domain_name, Counter())
            if reference_id in predicted_ids:
                agreement_cases.append(
                    {
                        "source_key": key,
                        "reference_standard_concept_id": reference_id,
                        "predicted_concept_ids": predicted_ids,
                    }
                )
                bucket["agreement"] += 1
            else:
                disagreement_cases.append(
                    {
                        "source_key": key,
                        "reference_standard_concept_id": reference_id,
                        "predicted_concept_ids": predicted_ids,
                    }
                )
                bucket["disagreement"] += 1

        missing_reference_cases = [
            {
                "source_key": key,
                "reference_standard_concept_id": int(
                    row["reference_standard_concept_id"]
                ),
                "domain_id": row.get("domain_id"),
            }
            for key, row in reference_index.items()
        ]

        total_compared = len(agreement_cases) + len(disagreement_cases)
        summary_metrics = {
            "accuracy": round(len(agreement_cases) / total_compared, 6)
            if total_compared
            else 0.0,
            "coverage": round(total_compared / len(reference_mappings), 6)
            if reference_mappings
            else 0.0,
            "agreement_count": len(agreement_cases),
            "disagreement_count": len(disagreement_cases),
            "missing_reference_count": len(missing_reference_cases),
            "extra_prediction_count": len(extra_prediction_cases),
        }

        by_domain = {}
        if group_by_domain:
            by_domain = {
                domain_name: {
                    "agreement": counts["agreement"],
                    "disagreement": counts["disagreement"],
                }
                for domain_name, counts in sorted(by_domain_counts.items())
            }

        return {
            "summary_metrics": summary_metrics,
            "by_domain": by_domain,
            "agreement_cases": agreement_cases,
            "disagreement_cases": disagreement_cases,
            "missing_reference_cases": missing_reference_cases,
            "extra_prediction_cases": extra_prediction_cases,
        }

    def _backfill_candidate_metadata(
        self, candidate_union: list[dict[str, Any]], warnings: list[str]
    ) -> None:
        """Fill identity metadata for candidates surfaced only via embedding."""
        incomplete_ids = [
            row["concept_id"]
            for row in candidate_union
            if row.get("vocabulary_id") is None
        ]
        if not incomplete_ids:
            return
        if self._graph is None:
            warnings.append(
                "embedding-only candidates could not be enriched with identity "
                "metadata (graph service unavailable)"
            )
            return
        views = self._graph.concept_views(incomplete_ids)
        for row in candidate_union:
            if row.get("vocabulary_id") is not None:
                continue
            view = views.get(row["concept_id"])
            if view is None:
                continue
            row["concept_code"] = view.get("concept_code")
            row["vocabulary_id"] = view.get("vocabulary_id")
            row["domain_id"] = view.get("domain_id")
            row["concept_class_id"] = view.get("concept_class_id")
            if row.get("concept_name") is None:
                row["concept_name"] = view.get("concept_name")
            if row.get("standard_concept") is None:
                row["standard_concept"] = view.get("standard_concept")

    @staticmethod
    def _build_candidate_union(
        channels: dict[str, dict[str, Any]], overall_limit: int | None
    ) -> list[dict[str, Any]]:
        union: dict[int, dict[str, Any]] = {}
        channel_order = ("exact", "normalized", "fulltext", "embedding")
        for channel_name in channel_order:
            channel = channels.get(channel_name)
            if not channel:
                continue
            for item in channel.get("results", []):
                concept_id = int(item["concept_id"])
                record = union.setdefault(
                    concept_id,
                    {
                        "concept_id": concept_id,
                        "concept_name": item.get("concept_name"),
                        "concept_code": item.get("concept_code"),
                        "vocabulary_id": item.get("vocabulary_id"),
                        "domain_id": item.get("domain_id"),
                        "concept_class_id": item.get("concept_class_id"),
                        "standard_concept": item.get(
                            "standard_concept", item.get("is_standard")
                        ),
                        "retrieved_by": [],
                    },
                )
                record["retrieved_by"].append(channel_name)
                if "similarity" in item:
                    record["embedding_similarity"] = item["similarity"]
                if "ts_rank" in item:
                    record["fulltext_rank"] = item["ts_rank"]
        return list(union.values())[:overall_limit]

    @staticmethod
    def _summarise_edges(edges: dict[str, Any]) -> dict[str, Any]:
        counter: Counter[str] = Counter()
        for direction in ("outbound", "inbound"):
            for row in edges.get(direction, []):
                counter[row.get("predicate_kind", "UNKNOWN")] += 1
        return dict(sorted(counter.items()))

    @staticmethod
    def _mapping_source_key(row: dict[str, Any]) -> str | None:
        for key in ("source_key", "source_id", "source_term"):
            value = row.get(key)
            if value is not None:
                return str(value)
        return None

    @staticmethod
    def _extract_predicted_ids(row: dict[str, Any], *, top_k: int | None) -> list[int]:
        raw = row.get("predicted_standard_concept_ids")
        if raw is None:
            raw = row.get("predicted_concept_ids", [])
        concept_ids = [int(value) for value in raw]
        if top_k is not None:
            return concept_ids[: max(1, top_k)]
        return concept_ids
