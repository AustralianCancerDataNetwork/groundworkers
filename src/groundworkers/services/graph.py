from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, overload

from omop_alchemy.cdm.model import normalised_flag
from omop_alchemy.cdm.model.vocabulary import Concept, Concept_Relationship
from omop_graph.extensions.omop_alchemy import PredicateKind, RelationshipMapping
from omop_graph.reasoning.grounding import GroundingConstraints
from omop_graph.reasoning.resolvers.resolvers import (
    FullTextResolver,
    FullTextSynonymResolver,
)
from sqlalchemy import Text, cast, select

from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.adapters.omop_graph import EmbeddingTierUnavailable, OmopGraphAdapter
from groundworkers.base.ancestry import validate_ancestor_depth
from groundworkers.base.concept_payload import project_payload
from groundworkers.base.errors import GroundworkersError

__all__ = ["GraphService", "GroundingPlan"]

logger = logging.getLogger(__name__)

# omop-graph's relationship-classification sidecar table, populated by
# `omop-graph relationship-classification`. Its own declarative model, rather than
# a hand-written Core table: omop-graph already defines it on the shared
# declarative Base, so borrowing that keeps one definition instead of two and
# picks up its real column types.
#
# The `__table__` specifically, so `.c` access stays available. It matters that
# this is a `Table` and not the lowercase `table()` helper -- only `Table`
# participates in `schema_translate_map`, so a `TableClause` would compile
# unqualified even on a correctly configured engine and resolve through
# `search_path` while every CDM model beside it in the same query routed to the
# configured schema.
_RELATIONSHIP_MAPPING = RelationshipMapping.__table__


def _short_text(value: str, *, limit: int = 120) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


@dataclass(frozen=True)
class GroundingPlan:
    query: str
    limit: int
    constraints: GroundingConstraints
    tiers: tuple[tuple[Any, ...], ...]
    min_fulltext_overlap: float = 0.0


class GraphService:
    """Caller-facing graph domain logic backed by the omop-graph runtime.

    This service owns multi-step orchestration — hierarchy walks, edge and path
    assembly, neighbourhood shaping, standard-mapping, and grounding tier
    selection — composing the normalized primitives exposed by
    ``OmopGraphAdapter``. It never touches omop-graph internals directly; the
    adapter owns the backend and returns plain dicts/tuples.
    """

    # Predicate-kind presets for equivalency path queries.
    _IDENTITY_KINDS: frozenset = frozenset({PredicateKind.IDENTITY})
    _IDENTITY_AND_HIERARCHY_KINDS: frozenset = frozenset(
        {PredicateKind.IDENTITY, PredicateKind.HIERARCHY}
    )

    # DB-classification predicate kinds (as stored in relationship_mapping).
    _ASSOCIATION_KIND = "Association"
    _HIERARCHY_KIND = "Hierarchy"

    def __init__(
        self, adapter: OmopGraphAdapter, cdm: CDMAdapter | None = None
    ) -> None:
        self._adapter = adapter
        # Optional: only required by the classified-edge traversals below
        # (concept_associations / concept_extended_inheritance).
        self._cdm = cdm

    # ------------------------------------------------------------------
    # Primitive pass-throughs (single-operation, normalized by the adapter)
    # ------------------------------------------------------------------

    def get_concept(self, concept_id: int) -> dict[str, Any] | None:
        return self._adapter.get_concept(concept_id)

    def get_concept_by_code(
        self, vocabulary_id: str, code: str
    ) -> list[dict[str, Any]]:
        return self._adapter.get_concept_by_code(vocabulary_id, code)

    def concept_views(
        self, concept_ids: Sequence[int], *, strict: bool = False
    ) -> dict[int, dict[str, Any]]:
        """Batch-fetch normalized concept views keyed by concept_id.

        Thin passthrough to the adapter's batch lookup. Returns an empty dict
        for unknown ids or on backend failure (the adapter swallows enrichment
        errors), so callers can treat a missing key as "unknown concept".
        """
        if strict:
            return self._adapter.concept_views(concept_ids, strict=True)
        return self._adapter.concept_views(concept_ids)

    def canonicalize_domain(self, domain: str | None) -> str | None:
        """Canonical ``domain_id``, or ``None`` if the domain is unrecognised."""
        return self._adapter.canonicalize_domain(domain)

    def known_domains(self) -> tuple[str, ...]:
        return self._adapter.known_domains()

    def describe_unknown_domain(self, domain: str) -> str:
        return self._adapter.describe_unknown_domain(domain)

    @property
    def embedding_resolver_active(self) -> bool:
        return self._adapter.embedding_resolver_active

    @property
    def embedding_configuration_error(self) -> str | None:
        return getattr(self._adapter, "embedding_configuration_error", None)

    # ------------------------------------------------------------------
    # Hierarchy traversal
    # ------------------------------------------------------------------

    def has_ancestor(self, concept_id: int, ancestor_id: int) -> bool:
        """Check a single pair in the vocabulary's stored ancestry."""
        return self._adapter.has_ancestor(concept_id, ancestor_id)

    def get_stored_ancestor_maps(
        self, concept_ids: Sequence[int], max_depth: int
    ) -> dict[int, dict[int, dict[str, Any]]]:
        """Batch stored ancestry with true minimum distances and explicit self."""
        max_depth = validate_ancestor_depth(max_depth)
        ids = tuple(dict.fromkeys(concept_ids))
        rows = self._adapter.ancestor_rows(ids, max_separation=max_depth)
        all_ids = tuple(
            dict.fromkeys((*ids, *(row["ancestor_concept_id"] for row in rows)))
        )
        views = self._adapter.concept_views(all_ids, strict=True)
        missing = set(ids) - views.keys()
        if missing:
            raise GroundworkersError(
                "NOT_FOUND", f"Concepts not found: {sorted(missing)}"
            )
        maps = {cid: {cid: {**views[cid], "depth": 0}} for cid in ids}
        for row in rows:
            ancestor_id = row["ancestor_concept_id"]
            if ancestor_id not in views:
                raise GroundworkersError(
                    "QUERY_ERROR",
                    f"Ancestor metadata missing for concept {ancestor_id}",
                )
            maps[row["descendant_concept_id"]][ancestor_id] = {
                **views[ancestor_id],
                "depth": row["min_levels_of_separation"],
            }
        return maps

    def validate_ancestor_constraints(
        self,
        concept_class_ids: list[str] | None,
        vocabulary_ids: list[str] | None,
    ) -> None:
        self._adapter.validate_ancestor_constraints(concept_class_ids, vocabulary_ids)

    def get_ancestors(self, concept_id: int, max_depth: int) -> list[dict[str, Any]]:
        """Read stored non-self ancestry, retaining distinct zero-distance rows."""
        ancestors = self.get_stored_ancestor_maps([concept_id], max_depth)[concept_id]
        return sorted(
            (row for cid, row in ancestors.items() if cid != concept_id),
            key=lambda row: (row["depth"], row["concept_id"]),
        )

    @overload
    def get_descendants(
        self,
        concept_id: int,
        max_depth: int,
        *,
        concept_class_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    @overload
    def get_descendants(
        self,
        concept_id: int,
        max_depth: int,
        *,
        limit: int,
        offset: int = 0,
        concept_class_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]: ...

    def get_descendants(
        self,
        concept_id: int,
        max_depth: int,
        *,
        limit: int | None = None,
        offset: int = 0,
        concept_class_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]] | dict[str, Any]:
        """Return stored descendants, optionally filtered by class or paged."""
        if self._adapter.get_concept(concept_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        if limit is None and offset != 0:
            raise ValueError("offset requires a limit")
        rows, total = self._adapter.descendant_rows(
            concept_id,
            max_depth,
            limit=limit,
            offset=offset,
            concept_class_ids=concept_class_ids,
        )
        concept_ids = [row["descendant_concept_id"] for row in rows]
        views = self._adapter.concept_views(concept_ids, strict=True)
        descendants = [
            {
                **project_payload(views[row["descendant_concept_id"]], detail="flags"),
                "depth": row["min_levels_of_separation"],
            }
            for row in rows
        ]
        if limit is None:
            return descendants
        return {"descendants": descendants, "total": total}

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------

    def get_relationship_edges(
        self, concept_id: int, relationship_ids: list[str], limit: int
    ) -> list[dict[str, Any]]:
        return self._adapter.relationship_edges(concept_id, relationship_ids, limit)

    def get_edges(self, concept_id: int) -> dict[str, Any]:
        if self._adapter.get_concept(concept_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        outbound = self._adapter.edges(concept_id, direction="out", active_only=False)
        inbound = self._adapter.edges(concept_id, direction="in", active_only=False)

        other_ids = tuple(
            dict.fromkeys(
                [e["object_id"] for e in outbound] + [e["subject_id"] for e in inbound]
            )
        )
        views = self._adapter.concept_views(other_ids)

        return {
            "outbound": [
                {
                    "relationship_id": e["predicate_id"],
                    "predicate_kind": e["predicate_kind"],
                    "target_concept_id": e["object_id"],
                    "target_concept_name": self._name_of(views, e["object_id"]),
                    "valid": e["valid"],
                }
                for e in outbound
            ],
            "inbound": [
                {
                    "relationship_id": e["predicate_id"],
                    "predicate_kind": e["predicate_kind"],
                    "source_concept_id": e["subject_id"],
                    "source_concept_name": self._name_of(views, e["subject_id"]),
                    "valid": e["valid"],
                }
                for e in inbound
            ],
        }

    # ------------------------------------------------------------------
    # Classified-edge traversal (association / extended inheritance). These
    # queries use the CDM relationship table and its classification sidecar
    # because the graph adapter does not expose these edge kinds directly.
    # ------------------------------------------------------------------

    def get_associations(
        self,
        concept_id: int,
        *,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Enumerate ASSOCIATION-kind edges (therapeutic/associative links)."""
        return self._classified_edges(
            concept_id,
            predicate_kind=self._ASSOCIATION_KIND,
            direction=direction,
            predicate_subkinds=predicate_subkinds,
            active_only=active_only,
            limit=limit,
        )

    def get_extended_inheritance(
        self,
        concept_id: int,
        *,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Enumerate HIERARCHY-kind relationship edges (extended inheritance).

        This is the raw edge-level HIERARCHY view — NOT the concept_ancestor
        closure used by get_ancestors/get_descendants. See the tool docstring.
        """
        return self._classified_edges(
            concept_id,
            predicate_kind=self._HIERARCHY_KIND,
            direction=direction,
            predicate_subkinds=predicate_subkinds,
            active_only=active_only,
            limit=limit,
        )

    def _classified_edges(
        self,
        concept_id: int,
        *,
        predicate_kind: str,
        direction: str,
        predicate_subkinds: list[str] | None,
        active_only: bool,
        limit: int,
    ) -> dict[str, Any]:
        if self._cdm is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "This tool needs a direct CDM connection, which is not configured.",
            )
        if self._adapter.get_concept(concept_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")

        result: dict[str, Any] = {
            "concept_id": concept_id,
            "predicate_kind": predicate_kind,
        }
        with self._cdm.session() as session:
            if direction in ("out", "both"):
                result["outbound"] = self._query_classified_edges(
                    session,
                    concept_id,
                    predicate_kind,
                    predicate_subkinds,
                    active_only,
                    limit,
                    outbound=True,
                )
            if direction in ("in", "both"):
                result["inbound"] = self._query_classified_edges(
                    session,
                    concept_id,
                    predicate_kind,
                    predicate_subkinds,
                    active_only,
                    limit,
                    outbound=False,
                )
        return result

    @staticmethod
    def _query_classified_edges(
        session,
        concept_id: int,
        predicate_kind: str,
        predicate_subkinds: list[str] | None,
        active_only: bool,
        limit: int,
        *,
        outbound: bool,
    ) -> list[dict[str, Any]]:
        cr = Concept_Relationship
        seed_col = cr.concept_id_1 if outbound else cr.concept_id_2
        other_col = cr.concept_id_2 if outbound else cr.concept_id_1
        rm = RelationshipMapping.__table__
        mapping_rows = session.execute(
            select(
                rm.c.relationship_id,
                cast(rm.c.predicate_subkind, Text).label("predicate_subkind"),
            ).where(cast(rm.c.predicate_kind, Text) == predicate_kind),
            bind_arguments={"mapper": RelationshipMapping},
        ).all()
        subkind_by_relationship = {
            row.relationship_id: row.predicate_subkind for row in mapping_rows
        }
        relationship_ids = [
            relationship_id
            for relationship_id, subkind in subkind_by_relationship.items()
            if not predicate_subkinds or subkind in predicate_subkinds
        ]
        if not relationship_ids:
            return []
        stmt = (
            select(
                cr.relationship_id,
                Concept.concept_id,
                Concept.concept_name,
                Concept.vocabulary_id,
                Concept.domain_id,
                Concept.concept_class_id,
                Concept.standard_concept,
                cr.invalid_reason,
            )
            .select_from(cr)
            .join(Concept, Concept.concept_id == other_col)
            .where(
                seed_col == concept_id,
                cr.relationship_id.in_(relationship_ids),
            )
        )
        if active_only:
            stmt = stmt.where(cr.is_valid_expr())
        stmt = stmt.order_by(Concept.concept_name).limit(limit)

        id_key = "target_concept_id" if outbound else "source_concept_id"
        name_key = "target_concept_name" if outbound else "source_concept_name"
        edges: list[dict[str, Any]] = []
        for row in session.execute(stmt).all():
            edges.append(
                {
                    "relationship_id": row.relationship_id,
                    "predicate_subkind": subkind_by_relationship[row.relationship_id],
                    id_key: int(row.concept_id),
                    name_key: row.concept_name,
                    "vocabulary_id": row.vocabulary_id,
                    "domain_id": row.domain_id,
                    "concept_class_id": row.concept_class_id,
                    "standard_concept": row.standard_concept,
                    "valid": normalised_flag(row.invalid_reason) is None,
                }
            )
        return edges

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    def find_path(
        self,
        source_id: int,
        target_id: int,
        max_depth: int,
        predicate_kinds: frozenset | None = None,
        within_domain: bool = True,
    ) -> dict[str, Any]:
        if self._adapter.get_concept(source_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {source_id} was not found")
        if source_id == target_id:
            return {"found": True, "paths": [{"length": 0, "steps": []}]}
        if self._adapter.get_concept(target_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {target_id} was not found")

        raw_paths = self._adapter.shortest_paths(
            source_id,
            target_id,
            max_depth=max_depth,
            predicate_kinds=predicate_kinds,
            within_domain=within_domain,
        )
        if not raw_paths:
            return {"found": False, "paths": []}

        all_concept_ids: set[int] = set()
        for steps in raw_paths:
            for step in steps:
                all_concept_ids.add(step["subject_id"])
                all_concept_ids.add(step["object_id"])
        views = self._adapter.concept_views(tuple(all_concept_ids))

        serialised: list[dict[str, Any]] = []
        for steps in sorted(raw_paths, key=len):
            serialised_steps = [
                {
                    "subject_id": step["subject_id"],
                    "subject_name": self._name_of(views, step["subject_id"]),
                    "predicate": step["predicate"],
                    "predicate_kind": step["predicate_kind"],
                    "object_id": step["object_id"],
                    "object_name": self._name_of(views, step["object_id"]),
                }
                for step in steps
            ]
            serialised.append(
                {"length": len(serialised_steps), "steps": serialised_steps}
            )
        return {"found": True, "paths": serialised}

    def find_equivalency_path(
        self,
        source_id: int,
        target_id: int,
        max_depth: int,
        allow_hierarchical_traversal: bool = False,
    ) -> dict[str, Any]:
        kinds = (
            self._IDENTITY_AND_HIERARCHY_KINDS
            if allow_hierarchical_traversal
            else self._IDENTITY_KINDS
        )
        return self.find_path(
            source_id=source_id,
            target_id=target_id,
            max_depth=max_depth,
            predicate_kinds=kinds,
            within_domain=False,
        )

    # ------------------------------------------------------------------
    # Standard mapping
    # ------------------------------------------------------------------

    def map_to_standard(self, vocabulary_id: str, code: str) -> dict[str, Any]:
        source_list = self._adapter.get_concept_by_code(vocabulary_id, code)
        if not source_list:
            raise GroundworkersError(
                "NOT_FOUND", f"Concept {vocabulary_id}:{code} was not found"
            )
        source = source_list[0]

        if source["standard_concept"]:
            return {"source": source, "standard_concepts": [source]}

        edges = self._adapter.edges(
            source["concept_id"],
            direction="out",
            predicate_kinds=self._IDENTITY_KINDS,
            active_only=True,
        )
        target_ids = tuple(dict.fromkeys(e["object_id"] for e in edges))
        views = self._adapter.concept_views(target_ids)
        standard_concepts = [
            views[target_id]
            for target_id in target_ids
            if views.get(target_id) and views[target_id]["standard_concept"]
        ]
        return {"source": source, "standard_concepts": standard_concepts}

    # ------------------------------------------------------------------
    # Neighbourhood
    # ------------------------------------------------------------------

    def get_neighbors(
        self,
        concept_id: int,
        max_depth: int,
        predicate_kinds: list[str] | None,
        max_nodes: int,
        include_edges: bool,
    ) -> dict[str, Any]:
        if self._adapter.get_concept(concept_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")

        data = self._adapter.traverse_neighborhood(
            concept_id,
            predicate_kind_names=predicate_kinds,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        views = self._adapter.concept_views(data["neighbor_ids"])

        neighbors: list[dict[str, Any]] = []
        for nid in data["neighbor_ids"]:
            view = views.get(nid)
            if view:
                neighbors.append(
                    {
                        "concept_id": view["concept_id"],
                        "concept_name": view["concept_name"],
                        "vocabulary_id": view["vocabulary_id"],
                        "domain_id": view["domain_id"],
                        "concept_class_id": view["concept_class_id"],
                        "standard_concept": view["standard_concept"],
                    }
                )

        terminated_reason = data["terminated_reason"]
        return {
            "concept_id": concept_id,
            "neighbor_count": len(neighbors),
            "edge_count": data["edge_count"],
            "neighbors": neighbors,
            "edges": list(data["edges"]) if include_edges else [],
            "terminated_early": terminated_reason is not None,
            "terminated_reason": terminated_reason,
        }

    # ------------------------------------------------------------------
    # Grounding
    # ------------------------------------------------------------------

    def ground_with_plan(self, request: GroundingPlan) -> dict[str, Any]:
        """Execute a caller-supplied grounding plan: run tiers in order, keep the
        first tier that yields (FTS-overlap filtered) hits, then enrich and shape."""
        overall_started = time.perf_counter()
        logger.info(
            "concept_ground plan query=%r parent_ids=%s tiers=%s",
            _short_text(request.query),
            list(request.constraints.parent_ids)
            if request.constraints.parent_ids is not None
            else None,
            ["+".join(type(r).__name__ for r in tier) for tier in request.tiers],
        )

        results: list[dict[str, Any]] = []
        embedding_tier_detail: str | None = None
        for tier in request.tiers:
            tier_started = time.perf_counter()
            tier_name = "+".join(type(r).__name__ for r in tier)
            is_fts_tier = any(
                isinstance(r, (FullTextResolver, FullTextSynonymResolver)) for r in tier
            )
            try:
                hits = self._adapter.run_ground_tier(
                    tier,
                    request.query,
                    constraints=request.constraints,
                    limit=request.limit,
                )
            except EmbeddingTierUnavailable as exc:
                # Skip this tier only. The remaining lexical tiers are still useful,
                # and the reason is reported rather than silently dropped.
                embedding_tier_detail = exc.message
                logger.warning(
                    "concept_ground tier skipped query=%r tier=%s detail=%s",
                    _short_text(request.query),
                    tier_name,
                    exc.message,
                )
                continue
            # Drop FTS hits where fewer than min_fulltext_overlap of the query tokens
            # appear in the matched concept name, then fall through to a higher-quality tier.
            if hits and is_fts_tier and request.min_fulltext_overlap > 0.0:
                query_tokens = set(request.query.lower().split())
                results = [
                    h
                    for h in hits
                    if self._fts_overlap(query_tokens, h["matched_label"] or "")
                    >= request.min_fulltext_overlap
                ]
            else:
                results = list(hits)
            logger.info(
                "concept_ground tier done query=%r tier=%s duration_ms=%.1f raw=%d kept=%d",
                _short_text(request.query),
                tier_name,
                (time.perf_counter() - tier_started) * 1000.0,
                len(hits),
                len(results),
            )
            if results:
                break

        concept_ids = tuple(dict.fromkeys(h["concept_id"] for h in results))
        views = self._adapter.concept_views(concept_ids)

        matched_tier = results[0]["match_kind"] if results else None
        used_embedding = any(h["embedding_score"] is not None for h in results)
        payload = {
            "results": [
                self._merge_ground_view(
                    h,
                    views.get(h["concept_id"]),
                )
                for h in results
            ],
            "matched_tier": matched_tier,
            "used_embedding": used_embedding,
            "embedding_tier_detail": embedding_tier_detail,
        }
        logger.info(
            "concept_ground complete query=%r duration_ms=%.1f matched_tier=%r used_embedding=%s result_count=%d",
            _short_text(request.query),
            (time.perf_counter() - overall_started) * 1000.0,
            matched_tier,
            used_embedding,
            len(payload["results"]),
        )
        return payload

    async def async_ground_with_plan(self, request: GroundingPlan) -> dict[str, Any]:
        """Async grounding path that keeps query encoding on the MCP event loop."""

        overall_started = time.perf_counter()
        logger.info(
            "concept_ground plan query=%r parent_ids=%s tiers=%s",
            _short_text(request.query),
            list(request.constraints.parent_ids)
            if request.constraints.parent_ids is not None
            else None,
            ["+".join(type(r).__name__ for r in tier) for tier in request.tiers],
        )

        results: list[dict[str, Any]] = []
        embedding_tier_detail: str | None = None
        for tier in request.tiers:
            tier_started = time.perf_counter()
            tier_name = "+".join(type(r).__name__ for r in tier)
            is_fts_tier = any(
                isinstance(r, (FullTextResolver, FullTextSynonymResolver)) for r in tier
            )
            try:
                hits = await self._adapter.async_run_ground_tier(
                    tier,
                    request.query,
                    constraints=request.constraints,
                    limit=request.limit,
                )
            except EmbeddingTierUnavailable as exc:
                embedding_tier_detail = exc.message
                logger.warning(
                    "concept_ground tier skipped query=%r tier=%s detail=%s",
                    _short_text(request.query),
                    tier_name,
                    exc.message,
                )
                continue
            if hits and is_fts_tier and request.min_fulltext_overlap > 0.0:
                query_tokens = set(request.query.lower().split())
                results = [
                    hit
                    for hit in hits
                    if self._fts_overlap(query_tokens, hit["matched_label"] or "")
                    >= request.min_fulltext_overlap
                ]
            else:
                results = list(hits)
            logger.info(
                "concept_ground tier done query=%r tier=%s duration_ms=%.1f raw=%d kept=%d",
                _short_text(request.query),
                tier_name,
                (time.perf_counter() - tier_started) * 1000.0,
                len(hits),
                len(results),
            )
            if results:
                break

        concept_ids = tuple(dict.fromkeys(hit["concept_id"] for hit in results))
        views = self._adapter.concept_views(concept_ids)
        matched_tier = results[0]["match_kind"] if results else None
        used_embedding = any(hit["embedding_score"] is not None for hit in results)
        payload = {
            "results": [
                self._merge_ground_view(
                    hit,
                    views.get(hit["concept_id"]),
                )
                for hit in results
            ],
            "matched_tier": matched_tier,
            "used_embedding": used_embedding,
            "embedding_tier_detail": embedding_tier_detail,
        }
        logger.info(
            "concept_ground complete query=%r duration_ms=%.1f matched_tier=%r "
            "used_embedding=%s result_count=%d",
            _short_text(request.query),
            (time.perf_counter() - overall_started) * 1000.0,
            matched_tier,
            used_embedding,
            len(payload["results"]),
        )
        return payload

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _name_of(views: dict[int, dict[str, Any]], concept_id: int) -> str | None:
        view = views.get(concept_id)
        return view["concept_name"] if view else None

    @staticmethod
    def _fts_overlap(query_tokens: set[str], concept_label: str) -> float:
        if not query_tokens:
            return 1.0
        label_tokens = set(concept_label.lower().split())
        return len(query_tokens & label_tokens) / len(query_tokens)

    @staticmethod
    def _merge_ground_view(
        hit: dict[str, Any],
        view: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Shape one grounded hit, reporting strict standard/classification flags.

        ``standard_concept`` is true only for raw OMOP flag ``'S'`` and
        ``classification_concept`` only for ``'C'``, per Groundworkers' public
        concept contract. Both are false when the flag is unknown or unset.
        """
        base = (
            project_payload(view, detail="flags")
            if view
            else {
                "concept_id": hit["concept_id"],
                "concept_name": hit["concept_name"],
                "vocabulary_id": None,
                "domain_id": None,
                "concept_code": None,
                "concept_class_id": None,
                "standard_concept": False,
                "classification_concept": False,
                "is_active": None,
            }
        )
        return {
            **base,
            "match_kind": hit["match_kind"],
            "matched_label": hit["matched_label"],
            "total_score": hit["total_score"],
            "relevance": hit["relevance"],
            "parsimony_penalty": hit["parsimony_penalty"],
            "broadness_bonus": hit["broadness_bonus"],
            "embedding_score": hit["embedding_score"],
            "separation": hit["separation"],
            "standardized_from": hit["standardized_from"],
        }
