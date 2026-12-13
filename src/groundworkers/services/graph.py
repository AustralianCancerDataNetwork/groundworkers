from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import zip_longest
from time import perf_counter
from typing import Any, Literal, overload

from omop_alchemy.cdm.model import normalised_flag
from omop_alchemy.cdm.model.vocabulary import Concept, Concept_Relationship
from omop_graph.extensions.relationship_classification import (
    PredicateKind,
    RelationshipMapping,
)
from omop_graph.graph.model.matches import LabelMatchKind
from omop_graph.reasoning.grounding import GroundingConstraints
from omop_graph.reasoning.resolvers.resolvers import (
    CandidateHit,
    CandidateResolver,
    EmbeddingResolver,
    ExactLabelResolver,
    FullTextResolver,
)
from sqlalchemy import Text, cast, select

from groundworkers.adapters._concept_set_queries import (
    ConceptSetEntry,
    ConceptSetMembers,
)
from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.adapters.omop_graph import (
    EmbeddingTierUnavailable,
    OmopGraphAdapter,
    parse_predicate_kinds,
)
from groundworkers.base.ancestry import validate_ancestor_depth
from groundworkers.base.concept_payload import project_payload
from groundworkers.base.errors import GroundworkersError, short_log_text
from groundworkers.base.relationships import (
    MAPPING_RELATIONSHIP_IDS,
    MAPS_TO_IDS,
    MAPS_TO_UNIT_IDS,
    MAPS_TO_VALUE_IDS,
)
from groundworkers.base.workers import run_blocking, run_in_worker
from groundworkers.services.vocab import VocabService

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


@dataclass(frozen=True)
class GroundingPlan:
    query: str
    limit: int
    constraints: GroundingConstraints
    tiers: tuple[tuple[Any, ...], ...]
    min_fulltext_overlap: float = 0.0


_GENERIC_GROUNDING_WORDS = frozenset({"other", "unknown", "test", "result"})


class _NormalizedGroundingResolver(CandidateResolver):
    def __init__(self, vocab: VocabService, request: GroundingPlan) -> None:
        super().__init__(LabelMatchKind.PARTIAL, synonym=False)
        self._vocab = vocab
        self._request = request

    def resolve(self, kg, query, concept_filter=None, limit=None, **kwargs):
        filters = self._request.constraints.concept_filter
        parents = self._request.constraints.parent_ids
        domain = filters.domains[0] if filters and filters.domains else None
        vocabulary = (
            filters.vocabularies[0] if filters and filters.vocabularies else None
        )
        if not (domain or vocabulary or parents):
            return ()
        hits = self._vocab.search_normalized(
            query,
            domain=domain,
            vocabulary_id=vocabulary,
            active_only=bool(filters and filters.require_active),
            include_synonyms=True,
            parent_ids=list(parents) if parents else None,
            map_to_descendants=bool(parents),
            limit=self._request.limit + 1,
        )
        return [
            CandidateHit(
                hit.concept_id,
                self.match_kind,
                hit.matched_synonym or hit.concept_name,
                hit.matched_synonym is not None,
            )
            for hit in hits
        ]


@dataclass
class _GroundingRun:
    tiers: list[str] = field(default_factory=list)
    ranked: list[list[dict[str, Any]]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    embedding_detail: str | None = None

    def results(self) -> list[dict[str, Any]]:
        ranked = (
            row
            for group in zip_longest(*self.ranked)
            for row in group
            if row is not None
        )
        results: dict[int, dict[str, Any]] = {}
        for row in ranked:
            results.setdefault(row["concept_id"], row)
        return list(results.values())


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
        self,
        adapter: OmopGraphAdapter,
        cdm: CDMAdapter | None = None,
        *,
        vocab: VocabService | None = None,
    ) -> None:
        self._adapter = adapter
        # Optional: only required by the classified-edge traversals below
        # (concept_associations / concept_extended_inheritance).
        self._cdm = cdm
        self._vocab = vocab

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

    def concept_set_members(
        self,
        included: Sequence[ConceptSetEntry],
        excluded: Sequence[ConceptSetEntry],
        *,
        domain_id: str | None,
        limit: int,
    ) -> ConceptSetMembers:
        """Resolve a concept-set expression's members in the database."""
        return self._adapter.concept_set_members(
            included, excluded, domain_id=domain_id, limit=limit
        )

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

    def embedding_resolver(self) -> Any:
        return self._adapter.embedding_resolver()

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
        limit: int | None,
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

    def get_edges(
        self,
        concept_id: int,
        *,
        limit: int | None,
        relationship_ids: list[str] | None = None,
        predicate_kinds: list[str] | None = None,
    ) -> dict[str, Any]:
        selected_kinds = parse_predicate_kinds(predicate_kinds)
        if self._adapter.get_concept(concept_id) is None:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")

        def fetch(direction: Literal["in", "out"]) -> list[dict[str, Any]]:
            edges = self._adapter.edges(
                concept_id,
                direction=direction,
                predicate_kinds=selected_kinds,
                relationship_ids=relationship_ids,
                active_only=False,
            )
            return edges

        outbound, inbound = fetch("out"), fetch("in")

        other_ids = tuple(
            dict.fromkeys(
                [e["object_id"] for e in outbound] + [e["subject_id"] for e in inbound]
            )
        )
        views = self._adapter.concept_views(other_ids)
        selected: dict[str, list[dict[str, Any]]] = {}
        totals: dict[str, int] = {}
        counts: dict[str, dict[str, int]] = {}
        for direction, edges in (("outbound", outbound), ("inbound", inbound)):
            rows = self._serialise_relationship_edges(direction, edges, views)
            totals[direction] = len(rows)
            relationship_count: Counter[str] = Counter()
            for row in rows:
                relationship_count[str(row["relationship_id"])] += 1
            counts[direction] = dict(sorted(relationship_count.items()))
            selected[direction] = rows if limit is None else rows[:limit]
        returned = sum(map(len, selected.values()))
        total = sum(totals.values())
        return {
            "concept_id": concept_id,
            **selected,
            "total": total,
            "returned": returned,
            "truncated": returned < total,
            "direction_totals": totals,
            "relationship_counts": counts,
        }

    @staticmethod
    def _serialise_relationship_edges(
        direction: str,
        edges: Sequence[dict[str, Any]],
        views: dict[int, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        concept_key = "target_concept" if direction == "outbound" else "source_concept"
        rows = []
        for edge in edges:
            other_id = (
                edge["object_id"] if direction == "outbound" else edge["subject_id"]
            )
            view = views.get(other_id)
            related = (
                project_payload(view, detail="full")
                if view
                else {"concept_id": other_id}
            )
            rows.append(
                {
                    "relationship_id": edge["predicate_id"],
                    "predicate_kind": edge["predicate_kind"],
                    "relationship_valid": edge["valid"],
                    concept_key: related,
                }
            )
        rows.sort(key=GraphService._relationship_sort_key)
        return rows

    @staticmethod
    def _relationship_sort_key(row: dict[str, Any]) -> tuple[int, str, int]:
        concept = row.get("target_concept", row.get("source_concept", {}))
        relationship_id = row["relationship_id"]
        kind = row["predicate_kind"]
        if relationship_id in MAPPING_RELATIONSHIP_IDS:
            priority = 0
        elif kind == PredicateKind.HIERARCHY.name:
            priority = 1
        else:
            priority = 2
        return priority, relationship_id, concept["concept_id"]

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
        raw: dict[str, list[dict[str, Any]]] = {}
        with self._cdm.session() as session:
            if direction in ("out", "both"):
                raw["outbound"] = self._query_classified_edges(
                    session,
                    concept_id,
                    predicate_kind,
                    predicate_subkinds,
                    active_only,
                    limit,
                    outbound=True,
                )
            if direction in ("in", "both"):
                raw["inbound"] = self._query_classified_edges(
                    session,
                    concept_id,
                    predicate_kind,
                    predicate_subkinds,
                    active_only,
                    limit,
                    outbound=False,
                )
        other_ids = tuple(
            dict.fromkeys(
                row["other_concept_id"] for rows in raw.values() for row in rows
            )
        )
        views = self._adapter.concept_views(other_ids)
        result.update(self._shape_classified_edges(raw, views))
        return result

    @staticmethod
    def _shape_classified_edges(
        rows_by_direction: dict[str, list[dict[str, Any]]],
        views: dict[int, dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        shaped = {}
        for direction, rows in rows_by_direction.items():
            concept_key = (
                "target_concept" if direction == "outbound" else "source_concept"
            )
            shaped[direction] = [
                {
                    "relationship_id": row["relationship_id"],
                    "predicate_subkind": row["predicate_subkind"],
                    concept_key: project_payload(
                        views[row["other_concept_id"]], detail="full"
                    )
                    if row["other_concept_id"] in views
                    else {"concept_id": row["other_concept_id"]},
                    "relationship_valid": row["relationship_valid"],
                }
                for row in rows
            ]
        return shaped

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
                other_col.label("other_concept_id"),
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

        edges: list[dict[str, Any]] = []
        for row in session.execute(stmt).all():
            edges.append(
                {
                    "relationship_id": row.relationship_id,
                    "predicate_subkind": subkind_by_relationship[row.relationship_id],
                    "other_concept_id": int(row.other_concept_id),
                    "relationship_valid": normalised_flag(row.invalid_reason) is None,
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
                "NOT_FOUND",
                f"Concept {vocabulary_id}:{code} was not found.",
                target="concept_code",
                hint="Verify the vocabulary and code. For a term without a verified code, use concept_candidate_bundle.",
            )
        source = source_list[0]

        if source["standard_concept"]:
            return {
                "source": source,
                "standard_concepts": [source],
                "value_concepts": [],
                "other_links": [],
            }

        edges = self._adapter.edges(
            source["concept_id"],
            direction="out",
            active_only=True,
        )
        mapping_edges = [
            e for e in edges if e["predicate_id"] in MAPPING_RELATIONSHIP_IDS
        ]
        identity_edges = [
            e for e in edges if e["predicate_kind"] == PredicateKind.IDENTITY.name
        ]
        maps_to_edges = [e for e in mapping_edges if e["predicate_id"] in MAPS_TO_IDS]
        value_edges = [
            e
            for e in mapping_edges
            if e["predicate_id"] in MAPS_TO_VALUE_IDS | MAPS_TO_UNIT_IDS
        ]
        other_edges = [
            e
            for e in identity_edges
            if e["predicate_id"] not in MAPPING_RELATIONSHIP_IDS
        ]
        target_ids = tuple(
            dict.fromkeys(e["object_id"] for e in (*mapping_edges, *identity_edges))
        )
        views = self._adapter.concept_views(target_ids)
        standard_concepts = [
            views[target_id]
            for target_id in dict.fromkeys(e["object_id"] for e in maps_to_edges)
            if views.get(target_id) and views[target_id]["standard_concept"]
        ]
        value_concepts = [
            {
                "relationship_id": edge["predicate_id"],
                "target_concept": views[edge["object_id"]],
            }
            for edge in value_edges
            if edge["object_id"] in views
            and views[edge["object_id"]]["standard_concept"]
        ]
        other_links = [
            {
                "relationship_id": edge["predicate_id"],
                "target_concept": views[edge["object_id"]],
            }
            for edge in other_edges
            if edge["object_id"] in views
        ]
        return {
            "source": source,
            "standard_concepts": standard_concepts,
            "value_concepts": value_concepts,
            "other_links": other_links,
        }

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
                neighbors.append(project_payload(view, detail="full"))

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
        """Return exact hits or interleave available lexical and embedding hits."""
        run = _GroundingRun()
        if self._generic_query(request.query):
            return self._grounding_result(request, run)
        log_query = short_log_text(request.query)
        for tier in request.tiers:
            started = perf_counter()
            name, members = self._ground_tier_strategy(tier, request)
            if name == "partial" and run.ranked:
                break
            run.tiers.append(name)
            sources: list[int] = []
            options = self._ground_tier_options(request, sources)
            try:
                hits = self._adapter.run_ground_tier(members, request.query, **options)
            except EmbeddingTierUnavailable as exc:
                run.embedding_detail = exc.message
                logger.warning(
                    "concept_ground tier skipped query=%r tier=%s duration_ms=%.1f detail=%s",
                    log_query,
                    name,
                    (perf_counter() - started) * 1000,
                    exc.message,
                )
                continue
            ranked = self._filter_ground_tier(name, hits, sources, request, run)
            logger.info(
                "concept_ground tier done query=%r tier=%s duration_ms=%.1f raw=%d kept=%d",
                log_query,
                name,
                (perf_counter() - started) * 1000,
                len(hits),
                len(ranked),
            )
            if ranked:
                run.ranked.append(ranked)
                if name == "exact":
                    break
        return self._grounding_result(request, run)

    async def async_ground_with_plan(self, request: GroundingPlan) -> dict[str, Any]:
        """Run grounding with native async query encoding."""
        run = _GroundingRun()
        if self._generic_query(request.query):
            return self._grounding_result(request, run)
        log_query = short_log_text(request.query)
        for tier in request.tiers:
            started = perf_counter()
            name, members = await run_blocking(
                self._ground_tier_strategy, tier, request
            )
            if name == "partial" and run.ranked:
                break
            run.tiers.append(name)
            sources: list[int] = []
            options = self._ground_tier_options(request, sources)
            try:
                hits = await self._adapter.async_run_ground_tier(
                    members, request.query, **options
                )
            except EmbeddingTierUnavailable as exc:
                run.embedding_detail = exc.message
                logger.warning(
                    "concept_ground tier skipped query=%r tier=%s duration_ms=%.1f detail=%s",
                    log_query,
                    name,
                    (perf_counter() - started) * 1000,
                    exc.message,
                )
                continue
            ranked = await run_in_worker(
                self._filter_ground_tier, name, hits, sources, request, run
            )
            logger.info(
                "concept_ground tier done query=%r tier=%s duration_ms=%.1f raw=%d kept=%d",
                log_query,
                name,
                (perf_counter() - started) * 1000,
                len(hits),
                len(ranked),
            )
            if ranked:
                run.ranked.append(ranked)
                if name == "exact":
                    break
        return self._grounding_result(request, run)

    @staticmethod
    def _generic_query(query: str) -> bool:
        words = set(re.findall(r"[^\W_]+", query.casefold()))
        return bool(words and words <= _GENERIC_GROUNDING_WORDS)

    def _ground_tier_strategy(
        self, tier: tuple[Any, ...], request: GroundingPlan
    ) -> tuple[str, tuple[Any, ...]]:
        if isinstance(tier[0], ExactLabelResolver):
            return "exact", tier
        if isinstance(tier[0], FullTextResolver):
            if self._vocab is not None and not self._vocab.fts_available:
                return "normalized", (
                    _NormalizedGroundingResolver(self._vocab, request),
                )
            return "fulltext", tier
        if isinstance(tier[0], EmbeddingResolver):
            return "embedding", tier
        return "partial", tier

    def _ground_tier_options(
        self, request: GroundingPlan, sources: list[int]
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "constraints": request.constraints,
            "limit": request.limit + 1,
        }
        filters = request.constraints.concept_filter
        if self._vocab is not None and filters and filters.domains:
            options["sources"] = sources
        return options

    def _filter_ground_tier(
        self,
        name: str,
        hits: list[dict[str, Any]],
        sources: list[int],
        request: GroundingPlan,
        run: _GroundingRun,
    ) -> list[dict[str, Any]]:
        filters = request.constraints.concept_filter
        domains = filters.domains if filters else None
        parents = request.constraints.parent_ids
        if domains and sources and self._vocab is not None:
            outside = {
                (
                    target.concept["concept_id"],
                    target.concept["concept_name"],
                    target.concept["domain_id"],
                )
                for mapping in self._vocab.navigate_to_standard(sources)
                for target in mapping.targets
                if target.relationship_id in MAPS_TO_IDS
                and target.concept["domain_id"] not in domains
            }
            if outside:
                names = ", ".join(
                    f"{label} ({cid}, {domain})"
                    for cid, label, domain in sorted(outside)[:5]
                )
                if len(outside) > 5:
                    names += f", and {len(outside) - 5} more"
                run.warnings.append(
                    f"{name} matches map outside the requested domain: {names}."
                )
        ids = tuple(dict.fromkeys(hit["concept_id"] for hit in hits))
        views = self._adapter.concept_views(ids) if ids else {}
        eligible = (
            self._vocab.descendant_concept_ids(set(ids), parents)
            if ids and parents and self._vocab is not None
            else set(ids)
        )
        rows = []
        for hit in hits:
            concept_id = hit["concept_id"]
            row = self._merge_ground_view(hit, views.get(concept_id))
            if (
                concept_id not in eligible
                or (domains and row["domain_id"] not in domains)
                or (filters and filters.require_active and row["is_active"] is not True)
                or (
                    name == "fulltext"
                    and request.min_fulltext_overlap > 0
                    and self._fts_overlap(
                        set(request.query.lower().split()), hit["matched_label"] or ""
                    )
                    < request.min_fulltext_overlap
                )
            ):
                continue
            row["tier"] = name
            rows.append(row)
        return rows

    @staticmethod
    def _grounding_result(request: GroundingPlan, run: _GroundingRun) -> dict[str, Any]:
        rows = run.results()
        short_circuited = bool(
            rows and run.tiers == ["exact"] and len(request.tiers) > 1
        )
        exact_standard = {
            row["concept_id"]
            for row in rows
            if row["tier"] == "exact" and row["standard_concept"]
        }
        return {
            "results": rows[: request.limit],
            "result_count": len(rows),
            "status": "ambiguous"
            if len(exact_standard) > 1
            else ("ok" if rows else "no_match"),
            "matched_tier": rows[0]["match_kind"] if rows else None,
            "used_embedding": any(row["embedding_score"] is not None for row in rows),
            "embedding_tier_detail": run.embedding_detail,
            "exhausted_tiers": run.tiers,
            "short_circuited": short_circuited,
            "warnings": run.warnings,
        }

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
