from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from omop_alchemy.cdm.model import normalised_flag
from omop_alchemy.cdm.model.vocabulary import (
    Concept,
    Concept_Class,
    Concept_Relationship,
    Domain,
    Vocabulary,
)
from omop_graph.extensions.relationship_classification import (
    PredicateKind,
    RelationshipMapping,
)
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.capabilities.embeddings import (
    KnowledgeGraphEmbeddingConfiguration,
)
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import DEFAULT_EDGE_FILTER, EdgeFilter
from omop_graph.graph.model.matches import LabelMatchKind
from omop_graph.graph.paths import find_shortest_paths
from omop_graph.graph.traverse import traverse
from omop_graph.oaklib_interface.unsupported import OMOPUnsupportedError
from omop_graph.reasoning.grounding import GroundingConstraints, ground_term
from omop_graph.reasoning.resolvers.resolver_pipeline import ResolverPipeline
from omop_graph.reasoning.resolvers.resolvers import EmbeddingResolver
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError, NoResultFound
from sqlalchemy.orm import Session, sessionmaker

from groundworkers.adapters._concept_set_queries import (
    ConceptSetEntry,
    ConceptSetMembers,
    q_count,
    q_first_ids,
    q_kept_bases,
    q_outside_domain,
    q_resolved_ids,
    q_scoped_member_ids,
)
from groundworkers.adapters._omop_graph_ancestry import (
    AncestorRow,
    DescendantRow,
    q_ancestor_rows,
    q_descendant_count,
    q_descendant_rows,
    q_has_ancestor,
)
from groundworkers.adapters._omop_graph_embedding import VocabularyEmbeddingResolver
from groundworkers.base.concept_payload import serialise_concept_view
from groundworkers.base.domain_names import DomainNameResolver
from groundworkers.base.errors import (
    GroundworkersError,
    is_query_canceled,
    query_timeout_error,
)
from groundworkers.base.lazy import LazyValue
from groundworkers.base.workers import run_blocking

if TYPE_CHECKING:
    import numpy as np
    from oa_configurator import ResolvedModel
    from omop_emb.backends import EmbeddingStoreReader
    from omop_llm import ModelBackend

logger = logging.getLogger(__name__)


def parse_predicate_kinds(
    names: list[str] | None,
) -> frozenset[PredicateKind] | None:
    """Parse relationship kinds case-insensitively, rejecting unknown names."""
    if names is None:
        return None
    by_name = {kind.name.upper(): kind for kind in PredicateKind}
    parsed: set[PredicateKind] = set()
    for name in names:
        kind = by_name.get(name.upper())
        if kind is None:
            raise GroundworkersError(
                "INVALID_INPUT",
                f"Unknown predicate_kind {name!r}. Valid values: {sorted(by_name)}",
            )
        parsed.add(kind)
    return frozenset(parsed)


class EmbeddingTierUnavailable(GroundworkersError):
    """The embedding tier could not run; lexical tiers remain usable.

    Raised instead of failing a whole grounding request so ``GraphService`` can skip
    the embedding tier and continue down the tier plan.
    """

    def __init__(self, message: str) -> None:
        super().__init__("BACKEND_UNAVAIL", message)


class _GroundingPipeline(ResolverPipeline):
    def __init__(self, resolvers: tuple[Any, ...], sources: list[int], limit: int):
        super().__init__(resolvers=resolvers)
        self.sources = sources
        self.limit = limit

    def resolve(self, *args: Any, **kwargs: Any):
        for hit in super().resolve(*args, **kwargs):
            if len(self.sources) < self.limit:
                self.sources.append(hit.concept_id)
            yield hit


class OmopGraphAdapter:
    """Dependency-shaped wrapper around the omop-graph backend runtime.

    This adapter owns everything omop-graph specific: the ``KnowledgeGraph``
    lifecycle and embedding configuration, translation of omop-graph/SQLAlchemy
    exceptions into ``GroundworkersError``, and a set of normalized *primitives*
    that each map to roughly one omop-graph operation and return plain dicts /
    tuples (never raw omop-graph objects).

    Multi-step orchestration (hierarchy walks, path assembly, grounding tier
    selection, neighbourhood shaping) lives in ``GraphService``, which composes
    these primitives. Keep this class dependency-shaped: no caller-facing policy.
    """

    def __init__(
        self,
        engine: Engine | Callable[[], Session],
        *,
        cdm_session_factory: Callable[[], Session] | None = None,
        embedding_backend_factory: Callable[[], EmbeddingStoreReader] | None = None,
        resolved_embedding_model: ResolvedModel | None = None,
        model_backend_factory: Callable[[], ModelBackend] | None = None,
        embedding_metric: str = "cosine",
        faiss_cache_dir: str | None = None,
    ) -> None:
        self._engine_compatibility_mode = (
            isinstance(engine, Engine) and cdm_session_factory is None
        )
        if isinstance(engine, Engine):
            self.engine: Engine | None = engine
            self._cdm_session_factory = cdm_session_factory or sessionmaker(bind=engine)
        else:
            self.engine = None
            self._cdm_session_factory = cdm_session_factory or engine
        self._embedding_backend_factory = embedding_backend_factory
        self._resolved_embedding_model = resolved_embedding_model
        self._model_backend_factory = model_backend_factory
        self._embedding_metric = embedding_metric
        self._faiss_cache_dir = faiss_cache_dir
        self._embedding_configuration_error: str | None = None
        self._embedding_configured = False
        self._kg = LazyValue(self._build_kg)
        self._model_backend = (
            LazyValue(model_backend_factory) if model_backend_factory else None
        )
        self._domain_names = DomainNameResolver(
            engine if self._engine_compatibility_mode else self._cdm_session_factory
        )

    @property
    def embedding_resolver_active(self) -> bool:
        """Whether the embedding grounding tier can actually produce candidates.

        Requires all three inputs, not just a valid store configuration: the vector
        store backend, the resolved model, and a callable model backend to encode the
        query. The read-oriented server builds the graph with ``write=False``, and
        omop-graph derives its on-demand query encoder from the *writer* interface —
        so without a Groundworkers-supplied encoder the embedding resolver would run
        and return nothing. Reporting active in that state is the silent-degradation
        failure this property exists to prevent.
        """

        try:
            self._get_kg()
        except GroundworkersError:
            return False
        return self._embedding_configured and self._model_backend_factory is not None

    @property
    def embedding_configuration_error(self) -> str | None:
        """Safe detail when embedding setup fell back to a lexical-only graph."""

        return self._embedding_configuration_error

    def embedding_resolver(self) -> EmbeddingResolver:
        """The resolver for the embedding grounding tier.

        It skips stored vectors for concepts the CDM lacks and searches on
        until it has k concepts that exist, which omop-graph's own resolver
        does not do yet.
        """

        return VocabularyEmbeddingResolver()

    def is_available(self) -> bool:
        try:
            self._get_kg()
            return True
        except GroundworkersError:
            return False

    def probe(self) -> tuple[bool, str | None]:
        """Return (available, detail) without raising."""
        try:
            self._get_kg()
            return True, self._embedding_configuration_error
        except GroundworkersError as exc:
            return False, exc.message
        except Exception as exc:
            return False, f"Graph probe failed with {type(exc).__name__}."

    def close(self) -> None:
        self._kg.clear()

    # ------------------------------------------------------------------
    # Normalized concept primitives
    # ------------------------------------------------------------------

    def get_concept(self, concept_id: int) -> dict[str, Any] | None:
        try:
            concept_view = self._get_kg().concept_view(concept_id)
        except Exception as exc:
            if self._is_not_found(exc):
                return None
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")
        return self._serialise_concept_view(concept_view)

    def get_concept_by_code(
        self, vocabulary_id: str, code: str
    ) -> list[dict[str, Any]]:
        try:
            kg = self._get_kg()
            matches = kg.concepts_by_code(vocabulary_id, code)
            concept_ids = tuple(
                concept_id for concept_id, is_valid in matches.items() if is_valid
            ) or tuple(matches)
            concept_views = kg.concept_views(concept_ids, sort=False)
        except Exception as exc:
            if self._is_not_found(exc):
                return []
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")
        return [self._serialise_concept_view(view) for view in concept_views]

    def concept_views(
        self, concept_ids: Sequence[int], *, strict: bool = False
    ) -> dict[int, dict[str, Any]]:
        """Batch-fetch normalized concept views keyed by concept_id.

        Returns an empty dict when no ids are supplied or the lookup fails, so
        callers can treat a missing key as "unknown concept" without special-casing
        backend errors during enrichment. With ``strict=True``, backend failures
        propagate instead; ancestry selection uses that mode to avoid false no-matches.
        """
        if not concept_ids:
            return {}
        kg = self._get_kg()
        try:
            views = kg.concept_views(tuple(concept_ids), sort=False)
        except Exception as exc:
            if strict:
                raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc
            return {}
        return {int(v.concept_id): self._serialise_concept_view(v) for v in views}

    # ------------------------------------------------------------------
    # Hierarchy primitives
    # ------------------------------------------------------------------

    def has_ancestor(self, concept_id: int, ancestor_id: int) -> bool:
        """Check a single pair in the vocabulary's stored ancestry."""
        try:
            with self._cdm_session_factory() as session:
                return bool(session.scalar(q_has_ancestor(concept_id, ancestor_id)))
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc

    def validate_ancestor_constraints(
        self,
        concept_class_ids: list[str] | None,
        vocabulary_ids: list[str] | None,
    ) -> None:
        """Validate exact catalogue IDs without scanning concept counts."""
        if concept_class_ids is None and vocabulary_ids is None:
            return
        requested = [
            (concept_class_ids, Concept_Class.concept_class_id, "concept classes"),
            (vocabulary_ids, Vocabulary.vocabulary_id, "vocabularies"),
        ]
        unknown = []
        try:
            with self._cdm_session_factory() as session:
                for values, column, label in requested:
                    if values is None:
                        continue
                    known = set(
                        session.execute(
                            select(column).where(column.in_(values))
                        ).scalars()
                    )
                    missing = set(values) - known
                    if missing:
                        unknown.append(f"{label}: {sorted(missing)}")
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc
        if unknown:
            raise ValueError(
                "Unknown ancestry constraints (" + "; ".join(unknown) + ")"
            )

    def ancestor_rows(
        self,
        descendant_ids: Sequence[int],
        *,
        max_separation: int | None = None,
        include_self: bool = False,
    ) -> list[AncestorRow]:
        """Read stored ancestry through the temporary upstream-compatible query."""
        statement = q_ancestor_rows(
            descendant_ids, max_separation=max_separation, include_self=include_self
        )
        if not descendant_ids:
            return []
        try:
            with self._cdm_session_factory() as session:
                return [
                    AncestorRow(
                        descendant_concept_id=row["descendant_concept_id"],
                        ancestor_concept_id=row["ancestor_concept_id"],
                        min_levels_of_separation=row["min_levels_of_separation"],
                        max_levels_of_separation=row["max_levels_of_separation"],
                    )
                    for row in session.execute(statement).mappings()
                ]
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc

    def descendant_rows(
        self,
        ancestor_id: int,
        max_separation: int,
        *,
        limit: int | None = None,
        offset: int = 0,
        concept_class_ids: Sequence[str] | None = None,
    ) -> tuple[list[DescendantRow], int]:
        """Read stored descendants and their exact count, optionally filtered or paged."""
        count_statement = q_descendant_count(
            ancestor_id, max_separation, concept_class_ids=concept_class_ids
        )
        rows_statement = q_descendant_rows(
            ancestor_id,
            max_separation,
            limit=limit,
            offset=offset,
            concept_class_ids=concept_class_ids,
        )
        try:
            with self._cdm_session_factory() as session:
                if concept_class_ids is not None:
                    known_classes = set(
                        session.scalars(
                            select(Concept_Class.concept_class_id).where(
                                Concept_Class.concept_class_id.in_(concept_class_ids)
                            )
                        )
                    )
                    unknown_classes = [
                        name for name in concept_class_ids if name not in known_classes
                    ]
                    if unknown_classes:
                        raise GroundworkersError(
                            "INVALID_INPUT",
                            "Unknown concept_class_ids: " + ", ".join(unknown_classes),
                        )
                total = int(session.scalar(count_statement) or 0)
                rows = [
                    DescendantRow(
                        descendant_concept_id=row["descendant_concept_id"],
                        min_levels_of_separation=row["min_levels_of_separation"],
                    )
                    for row in session.execute(rows_statement).mappings()
                ]
            return rows, total
        except GroundworkersError:
            raise
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc

    def concept_set_members(
        self,
        included: Sequence[ConceptSetEntry],
        excluded: Sequence[ConceptSetEntry],
        *,
        domain_id: str | None,
        limit: int,
    ) -> ConceptSetMembers:
        """Resolve a concept-set expression in SQL: exact totals, first IDs by concept_id."""
        try:
            with self._cdm_session_factory() as session:
                resolved_ids: list[int] = []
                resolved_total = 0
                if included:
                    resolved = q_resolved_ids(included, excluded, domain_id)
                    resolved_total = int(session.scalar(q_count(resolved)) or 0)
                    resolved_ids = list(session.scalars(q_first_ids(resolved, limit)))
                excluded_ids: list[int] = []
                excluded_total = 0
                if excluded:
                    removed = q_scoped_member_ids(excluded, domain_id)
                    excluded_total = int(session.scalar(q_count(removed)) or 0)
                    excluded_ids = list(session.scalars(q_first_ids(removed, limit)))
                entries = [*included, *excluded]
                bases = frozenset(cid for cid, _ in entries)
                outside: list[tuple[int, str, str | None]] = []
                outside_total = 0
                kept_bases = bases
                if domain_id is not None and included:
                    others = q_outside_domain(included, domain_id)
                    outside_total = int(session.scalar(q_count(others)) or 0)
                    outside = [
                        (int(cid), name, domain)
                        for cid, name, domain in session.execute(
                            others.order_by(Concept.concept_id).limit(10)
                        )
                    ]
                if domain_id is not None and entries:
                    kept_bases = frozenset(
                        session.scalars(q_kept_bases(entries, domain_id))
                    )
            return ConceptSetMembers(
                resolved_ids=resolved_ids,
                resolved_total=resolved_total,
                excluded_ids=excluded_ids,
                excluded_total=excluded_total,
                outside_domain=outside,
                outside_domain_total=outside_total,
                kept_bases=kept_bases,
            )
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc

    def parents(self, concept_id: int) -> tuple[int, ...]:
        try:
            return tuple(int(p) for p in self._get_kg().parents(concept_id))
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")

    # ------------------------------------------------------------------
    # Edge primitive
    # ------------------------------------------------------------------

    def relationship_edges(
        self, concept_id: int, relationship_ids: list[str], limit: int
    ) -> list[dict[str, Any]]:
        """Bounded active outbound rows; upstream target is omop-graph query API."""
        statement = (
            select(
                Concept_Relationship.concept_id_2, Concept_Relationship.relationship_id
            )
            .where(
                Concept_Relationship.concept_id_1 == concept_id,
                Concept_Relationship.relationship_id.in_(relationship_ids),
                func.coalesce(func.trim(Concept_Relationship.invalid_reason), "") == "",
            )
            .order_by(
                Concept_Relationship.concept_id_2, Concept_Relationship.relationship_id
            )
            .limit(limit)
        )
        try:
            with self._cdm_session_factory() as session:
                return [
                    {"target_concept_id": cid, "relationship_id": rid, "valid": True}
                    for cid, rid in session.execute(statement)
                ]
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR") from exc

    def edges(
        self,
        concept_id: int,
        *,
        direction: Literal["in", "out"],
        predicate_kinds: frozenset[PredicateKind] | None = None,
        relationship_ids: Sequence[str] | None = None,
        active_only: bool,
    ) -> list[dict[str, Any]]:
        """Return normalized edges for one concept (no concept-name enrichment).

        Each edge: ``{subject_id, object_id, predicate_id, predicate_kind, valid}``.
        Edges are not filtered by domain: attribute and mapping edges usually
        cross domains (Procedure -> Spec Anatomic Site, Condition -> Observation).
        """
        selected_kinds = predicate_kinds
        if selected_kinds is None and relationship_ids is None:
            selected_kinds = DEFAULT_EDGE_FILTER.predicate_kinds
        edge_filter = EdgeFilter(
            predicate_kinds=selected_kinds,
            predicate_ids=frozenset(relationship_ids)
            if relationship_ids is not None
            else None,
            active_only=active_only,
            within_domain=False,
        )
        try:
            raw = self._get_kg().edges(
                concept_id,
                direction=direction,
                edge_filter=edge_filter,
            )
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")
        return [
            {
                "subject_id": int(edge.subject_id),
                "object_id": int(edge.object_id),
                "predicate_id": edge.predicate_id,
                "predicate_kind": edge.predicate_kind.name,
                # EdgeView has no normalized activity property, so apply
                # omop-alchemy's canonical flag semantics directly.
                "valid": normalised_flag(edge.invalid_reason) is None,
            }
            for edge in raw
        ]

    # ------------------------------------------------------------------
    # Path primitive
    # ------------------------------------------------------------------

    def shortest_paths(
        self,
        source_id: int,
        target_id: int,
        *,
        max_depth: int,
        predicate_kinds: frozenset[PredicateKind] | None = None,
        within_domain: bool,
    ) -> list[list[dict[str, Any]]]:
        """Return shortest paths as lists of normalized steps (no name enrichment).

        Each step: ``{subject_id, object_id, predicate, predicate_kind}``.
        """
        kg = self._get_kg()
        try:
            paths, _trace = find_shortest_paths(
                kg,
                source_id,
                target_id,
                edge_filter=EdgeFilter(
                    predicate_kinds=(
                        predicate_kinds
                        if predicate_kinds is not None
                        else DEFAULT_EDGE_FILTER.predicate_kinds
                    ),
                    within_domain=within_domain,
                ),
                max_depth=max_depth,
            )
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")

        serialised: list[list[dict[str, Any]]] = []
        for path in paths:
            steps: list[dict[str, Any]] = []
            for step in path.steps:
                try:
                    pred_kind = kg.predicate_kind(step.predicate).name
                except Exception:
                    pred_kind = "UNKNOWN"
                steps.append(
                    {
                        "subject_id": int(step.subject.concept_id),
                        "object_id": int(step.object.concept_id),
                        "predicate": step.predicate,
                        "predicate_kind": pred_kind,
                    }
                )
            serialised.append(steps)
        return serialised

    # ------------------------------------------------------------------
    # Neighbourhood primitive
    # ------------------------------------------------------------------

    def traverse_neighborhood(
        self,
        concept_id: int,
        *,
        predicate_kind_names: list[str] | None,
        max_depth: int,
        max_nodes: int,
    ) -> dict[str, Any]:
        """Bounded BFS from a seed concept.

        Returns ``{neighbor_ids, edges, edge_count, terminated_reason}`` where
        ``edges`` are normalized (``{subject_id, predicate_id, predicate_kind, object_id}``)
        and ``neighbor_ids`` excludes the seed. Raises INVALID_INPUT for an unknown
        predicate-kind name.
        """
        pk_set = parse_predicate_kinds(predicate_kind_names)

        try:
            subgraph, graph_trace = traverse(
                kg=self._get_kg(),
                seeds=(concept_id,),
                edge_filter=EdgeFilter(predicate_kinds=pk_set)
                if pk_set is not None
                else DEFAULT_EDGE_FILTER,
                max_depth=max_depth,
                max_nodes=max_nodes,
                trace=True,  # always trace so we can report terminated_reason
            )
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")

        neighbor_ids = tuple(n for n in sorted(subgraph.nodes) if n != concept_id)
        edges = [
            {
                "subject_id": int(edge.subject_id),
                "predicate_id": edge.predicate_id,
                "predicate_kind": edge.predicate_kind.name,
                "object_id": int(edge.object_id),
            }
            for edge in subgraph.edges
        ]
        return {
            "neighbor_ids": neighbor_ids,
            "edges": edges,
            "edge_count": len(subgraph.edges),
            "terminated_reason": graph_trace.terminated_reason if graph_trace else None,
        }

    # ------------------------------------------------------------------
    # Grounding primitive
    # ------------------------------------------------------------------

    def run_ground_tier(
        self,
        resolvers: tuple[Any, ...],
        query: str,
        *,
        constraints: GroundingConstraints,
        limit: int,
        sources: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Run one resolver tier through omop-graph and normalize the hits.

        Returns ground hits without concept-view enrichment; ``GraphService`` adds
        vocabulary/domain/class fields and applies tier-selection policy.

        Raises ``EmbeddingTierUnavailable`` when an embedding tier cannot be encoded,
        so the caller can fall through to the remaining lexical tiers.
        """
        embedding = (
            self._encode_query(query) if self._is_embedding_tier(resolvers) else None
        )
        return self._ground_tier(
            resolvers, query, constraints, limit, embedding, sources
        )

    async def async_run_ground_tier(
        self,
        resolvers: tuple[Any, ...],
        query: str,
        *,
        constraints: GroundingConstraints,
        limit: int,
        sources: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Run a grounding tier with native async query encoding when needed."""
        embedding = (
            await self._async_encode_query(query)
            if self._is_embedding_tier(resolvers)
            else None
        )
        return await run_blocking(
            self._ground_tier, resolvers, query, constraints, limit, embedding, sources
        )

    def _ground_tier(
        self,
        resolvers: tuple[Any, ...],
        query: str,
        constraints: GroundingConstraints,
        limit: int,
        embedding: np.ndarray | None,
        sources: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        pipeline = (
            _GroundingPipeline(resolvers, sources, limit)
            if sources is not None
            else ResolverPipeline(resolvers=resolvers)
        )
        try:
            raw = ground_term(
                pipeline,
                self._get_kg(),
                query,
                query_embedding=embedding,
                constraints=constraints,
                max_candidates=limit,
            )
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")
        return [self._serialise_ground_hit(r) for r in raw]

    @staticmethod
    def _is_embedding_tier(resolvers: tuple[Any, ...]) -> bool:
        return any(isinstance(resolver, EmbeddingResolver) for resolver in resolvers)

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode the query text with the one configured Groundworkers model.

        The read-oriented graph is built with ``write=False``, and omop-graph's
        on-demand query encoding runs only through a write-capable interface. The
        query vector is therefore supplied explicitly here — a read-only operation
        that never touches the embedding store — using the same ``ModelBackend`` and
        ``EmbeddingRole.QUERY`` role as the embedding tools.
        """
        if self._model_backend is None:
            raise EmbeddingTierUnavailable(
                "The embedding tier needs a configured embedding model to encode the "
                "query. Configure groundworkers.embedding_model_name."
            )
        try:
            from omop_emb import EmbeddingReaderInterface, EmbeddingRole

            embedding = EmbeddingReaderInterface.generate_embeddings(
                self._model_backend.get(),
                query,
                role=EmbeddingRole.QUERY,
            )
        except Exception as exc:
            # Provider and store errors can carry endpoints or credentials, so report
            # the type only and let the remaining lexical tiers run.
            detail = (
                "The configured embedding model could not encode the query "
                f"({type(exc).__name__}); lexical tiers remain available."
            )
            logger.warning("%s", detail)
            raise EmbeddingTierUnavailable(detail) from exc
        if embedding.shape[0] != 1:
            raise EmbeddingTierUnavailable(
                "The configured embedding model returned an unexpected vector shape "
                f"{tuple(embedding.shape)} for one query."
            )
        return embedding

    async def _async_encode_query(self, query: str) -> np.ndarray:
        if self._model_backend is None:
            raise EmbeddingTierUnavailable(
                "The embedding tier needs a configured embedding model to encode the "
                "query. Configure groundworkers.embedding_model_name."
            )
        try:
            import numpy as np
            from omop_emb import EmbeddingRole

            vectors = await self._model_backend.get().async_embed_texts(
                [query],
                role=EmbeddingRole.QUERY,
            )
            embedding = np.asarray(vectors)
        except Exception as exc:
            detail = (
                "The configured embedding model could not encode the query "
                f"({type(exc).__name__}); lexical tiers remain available."
            )
            logger.warning("%s", detail)
            raise EmbeddingTierUnavailable(detail) from exc
        if embedding.ndim != 2 or embedding.shape[0] != 1:
            raise EmbeddingTierUnavailable(
                "The configured embedding model returned an unexpected vector shape "
                f"{tuple(embedding.shape)} for one query."
            )
        return embedding

    # ------------------------------------------------------------------
    # Vocabulary catalogue (raw backend query)
    # ------------------------------------------------------------------

    def get_vocabulary_catalogue(self) -> dict[str, Any]:
        vocab_stmt = (
            select(
                Vocabulary.vocabulary_id,
                Vocabulary.vocabulary_name,
                func.count(Concept.concept_id).label("concept_count"),
            )
            .outerjoin(Concept, Concept.vocabulary_id == Vocabulary.vocabulary_id)
            .group_by(Vocabulary.vocabulary_id, Vocabulary.vocabulary_name)
            .order_by(Vocabulary.vocabulary_id)
        )
        domain_stmt = (
            select(
                Domain.domain_id,
                Domain.domain_name,
                func.count(Concept.concept_id).label("concept_count"),
            )
            .outerjoin(Concept, Concept.domain_id == Domain.domain_id)
            .group_by(Domain.domain_id, Domain.domain_name)
            .order_by(Domain.domain_id)
        )
        class_stmt = select(
            Concept_Class.concept_class_id, Concept_Class.concept_class_name
        ).order_by(Concept_Class.concept_class_id)
        kg = self._get_kg()
        try:
            with kg.session_factory() as session:
                vocab_rows = session.execute(vocab_stmt).all()
                domain_rows = session.execute(domain_stmt).all()
                class_rows = session.execute(class_stmt).all()
        except Exception as exc:
            raise self._wrap_graph_error(exc, default_code="QUERY_ERROR")

        return {
            "vocabularies": [
                {
                    "vocabulary_id": r[0],
                    "vocabulary_name": r[1],
                    "concept_count": int(r[2]),
                }
                for r in vocab_rows
            ],
            "domains": [
                {"domain_id": r[0], "domain_name": r[1], "concept_count": int(r[2])}
                for r in domain_rows
            ],
            "concept_classes": [
                {"concept_class_id": r[0], "concept_class_name": r[1]}
                for r in class_rows
            ],
        }

    # ------------------------------------------------------------------
    # Domain normalization
    # ------------------------------------------------------------------

    def canonicalize_domain(self, domain: str | None) -> str | None:
        """Resolve a loosely-typed domain to its canonical ``domain_id``.

        Returns ``None`` for an unrecognised domain so the caller can reject it,
        which is distinct from ``None`` input meaning "no domain constraint".
        Use :meth:`describe_unknown_domain` to build the message.

        This previously matched against a hardcoded six-name tuple — the set
        ``domain_classify`` emits — so the other forty-four domains only worked
        when supplied in exactly the right case.
        """
        return self._domain_names.canonical(domain)

    def known_domains(self) -> tuple[str, ...]:
        """Every valid ``domain_id``, for validation and select lists."""
        return self._domain_names.known_domains()

    def describe_unknown_domain(self, domain: str) -> str:
        return self._domain_names.describe_unknown(domain)

    # ------------------------------------------------------------------
    # Internals — KG lifecycle, normalization, exception translation
    # ------------------------------------------------------------------

    def _get_kg(self) -> KnowledgeGraph:
        return self._kg.get()

    def _build_kg(self) -> KnowledgeGraph:
        # Fail fast with a clear message if the database is unreachable before
        # KnowledgeGraph has a chance to raise something opaque.
        try:
            with self._cdm_session_factory() as session:
                session.execute(select(Concept.concept_id).limit(1))
                session.execute(
                    select(RelationshipMapping.relationship_id).limit(1),
                    bind_arguments={"mapper": RelationshipMapping},
                )
        except Exception as exc:
            if is_query_canceled(exc):
                raise query_timeout_error() from exc
            if self._engine_compatibility_mode:
                raise GroundworkersError(
                    "BACKEND_UNAVAIL",
                    "This deployment keeps the vocabulary on its own database; "
                    "pass cdm_session_factory (PluginContext.cdm_session_factory) "
                    "when constructing OmopGraphAdapter.",
                ) from exc
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                f"Cannot connect to database ({type(exc).__name__}).",
            ) from exc

        emb_config: KnowledgeGraphEmbeddingConfiguration | None = None
        if (
            self._embedding_backend_factory is not None
            and self._resolved_embedding_model is not None
        ):
            try:
                from omop_emb import MetricType

                emb_config = KnowledgeGraphEmbeddingConfiguration(
                    metric_type=MetricType(self._embedding_metric),
                    backend=self._embedding_backend_factory(),
                    resolved_model=self._resolved_embedding_model,
                    write=False,
                    compute_missing_embeddings=False,
                    faiss_cache_dir=self._faiss_cache_dir,
                )
                self._embedding_configured = True
            except Exception as exc:
                # Broad except: lexical fallback is intentional.
                emb_config = None
                self._embedding_configured = False
                self._embedding_configuration_error = self._embedding_failure_detail(
                    exc
                )
                logger.warning("%s", self._embedding_configuration_error)

        try:
            return KnowledgeGraph(self._cdm_session_factory, emb_config=emb_config)
        except Exception as exc:
            if emb_config is None or is_query_canceled(exc):
                self._embedding_configured = False
                raise self._wrap_graph_error(exc, default_code="BACKEND_UNAVAIL")
            # The graph rejected the embedding configuration itself. Keep lexical
            # grounding available rather than failing the whole backend, and report
            # the reason as status detail instead of marking embeddings active.
            self._embedding_configured = False
            self._embedding_configuration_error = self._embedding_failure_detail(exc)
            logger.warning("%s", self._embedding_configuration_error)
            try:
                return KnowledgeGraph(self._cdm_session_factory, emb_config=None)
            except Exception as lexical_exc:
                raise self._wrap_graph_error(
                    lexical_exc, default_code="BACKEND_UNAVAIL"
                )

    @staticmethod
    def _embedding_failure_detail(exc: Exception) -> str:
        """Safe status detail for an embedding-configuration failure.

        Reports the exception type only: provider and database errors can carry
        endpoints, credentials, or connection strings in their messages.
        """
        return (
            "Embedding configuration failed with "
            f"{type(exc).__name__}; lexical grounding remains available."
        )

    # `Any`, not `object`: these are omop-graph view/result objects whose types
    # are not exported, so their attributes cannot be checked statically.
    def _serialise_concept_view(self, concept_view: Any) -> dict[str, Any]:
        """Full-detail concept payload. Shape owned by ``base.concept_payload``."""
        return serialise_concept_view(concept_view, detail="full")

    def _serialise_ground_hit(self, result: Any) -> dict[str, Any]:
        concept_id = int(result.concept_id)
        original_id = getattr(result, "original_id", None)
        standardized_from = None
        if original_id is not None and int(original_id) != concept_id:
            standardized_from = {
                "concept_id": int(original_id),
                "concept_name": getattr(result, "original_name", None),
            }
        emb_score = getattr(result, "embedding_score", None)
        return {
            "concept_id": concept_id,
            "concept_name": result.concept_name,
            "match_kind": self._label_match_kind_name(result.match_kind),
            "matched_label": getattr(result, "matched_concept_label", None),
            "total_score": round(float(result.total_score), 4),
            "relevance": round(float(getattr(result, "relevance", 0.0)), 4),
            "parsimony_penalty": round(
                float(getattr(result, "parsimony_penalty", 0.0)), 4
            ),
            "broadness_bonus": round(float(getattr(result, "broadness_bonus", 0.0)), 4),
            "embedding_score": round(float(emb_score), 4)
            if emb_score is not None
            else None,
            "separation": int(getattr(result, "separation", 0)),
            "standardized_from": standardized_from,
        }

    # omop-graph's LabelMatchKind member names mapped to Groundworkers' stable
    # public match_kind strings. Keyed by enum member rather than by ordinal value
    # so an upstream reordering cannot silently re-label a tier.
    _MATCH_KIND_NAMES: ClassVar[dict[LabelMatchKind, str]] = {
        LabelMatchKind.EXACT: "EXACT",
        LabelMatchKind.STARTS_WITH: "STARTS_WITH",
        LabelMatchKind.FTS: "FULLTEXT",
        LabelMatchKind.PARTIAL: "PARTIAL",
        LabelMatchKind.EMBEDDING: "EMBEDDING_NEAREST",
    }

    @classmethod
    def _label_match_kind_name(cls, match_kind: object) -> str:
        if isinstance(match_kind, LabelMatchKind):
            return cls._MATCH_KIND_NAMES.get(match_kind, match_kind.name)
        return str(match_kind)

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        if isinstance(exc, (NoResultFound, UnknownConceptError)):
            return True
        return any(
            cls.__name__
            in {"NotFoundError", "ConceptNotFoundError", "UnknownConceptError"}
            for cls in type(exc).__mro__
        )

    @staticmethod
    def _wrap_graph_error(exc: Exception, *, default_code: str) -> GroundworkersError:
        if is_query_canceled(exc):
            return query_timeout_error()
        if isinstance(exc, GroundworkersError):
            return exc
        if isinstance(exc, UnknownConceptError):
            return GroundworkersError("NOT_FOUND", str(exc))
        if isinstance(exc, OMOPUnsupportedError):
            return GroundworkersError("INVALID_INPUT", str(exc))
        current: BaseException | None = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, DBAPIError):
                return GroundworkersError(
                    "BACKEND_UNAVAIL",
                    f"The graph database is unavailable ({type(current).__name__}).",
                )
            current = current.__cause__ or current.__context__
        msg = str(exc)
        if "relationship classification" in msg or "relationship_mapping" in msg:
            return GroundworkersError(
                "BACKEND_UNAVAIL",
                "omop-graph setup incomplete — run: omop-graph relationship-classification",
            )
        return GroundworkersError(
            default_code,
            f"omop-graph operation failed with {type(exc).__name__}.",
        )
