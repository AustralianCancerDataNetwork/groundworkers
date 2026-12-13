from __future__ import annotations

from typing import Any

from omop_alchemy.cdm.query import ConceptFilter
from omop_graph.reasoning.grounding import GroundingConstraints
from omop_graph.reasoning.resolvers.resolvers import (
    ExactLabelResolver,
    ExactSynonymResolver,
    FullTextResolver,
    FullTextSynonymResolver,
    PartialLabelResolver,
    PartialSynonymResolver,
)

from groundworkers.base.errors import GroundworkersError
from groundworkers.base.replies import describe_truncation
from groundworkers.base.workers import run_blocking
from groundworkers.services.answer_grounding import AnswerGrounding
from groundworkers.services.graph import GraphService, GroundingPlan


class ConceptGroundingService:
    """Use-case policy for free-text grounding over the OMOP graph.

    The graph service owns omop-graph execution details.
    This service owns the caller-facing grounding strategy: domain normalization,
    optional ancestry constraints, tier ordering, and response explanation.
    """

    def __init__(
        self,
        graph: GraphService,
        *,
        min_fulltext_overlap: float = 0.0,
        max_depth: int = 5,
        answers: AnswerGrounding | None = None,
    ) -> None:
        self._graph = graph
        self._min_fulltext_overlap = min_fulltext_overlap
        self._max_depth = max_depth
        self._answers = answers

    def ground(
        self,
        query: str,
        *,
        limit: int,
        domain: str | None,
        vocabulary_id: str | None,
        parent_ids: tuple[int, ...] | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_embedding: bool = True,
        question_concept_id: int | None = None,
    ) -> dict[str, Any]:
        query = _validate_grounding_query(query, limit)
        filters = self._build_search_constraint(
            domain, vocabulary_id, standard_only=standard_only, active_only=active_only
        )
        if question_concept_id is not None:
            return self._answer_service(parent_ids).ground(
                query,
                question_concept_id,
                filters or ConceptFilter(),
                limit,
                include_embedding,
            )
        plan = self._grounding_plan(
            query, limit, filters, parent_ids, include_embedding
        )
        return self._grounding_response(
            self._graph.ground_with_plan(plan), plan, include_embedding
        )

    async def async_ground(
        self,
        query: str,
        *,
        limit: int,
        domain: str | None,
        vocabulary_id: str | None,
        parent_ids: tuple[int, ...] | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_embedding: bool = True,
        question_concept_id: int | None = None,
    ) -> dict[str, Any]:
        """MCP-facing grounding with native async embedding resolution."""
        query = _validate_grounding_query(query, limit)
        filters = await run_blocking(
            self._build_search_constraint, domain, vocabulary_id, standard_only=standard_only, active_only=active_only
        )
        if question_concept_id is not None:
            return await self._answer_service(parent_ids).async_ground(
                query,
                question_concept_id,
                filters or ConceptFilter(),
                limit,
                include_embedding,
            )
        plan = await run_blocking(
            self._grounding_plan, query, limit, filters, parent_ids, include_embedding
        )
        return self._grounding_response(
            await self._graph.async_ground_with_plan(plan), plan, include_embedding
        )

    def _grounding_plan(
        self,
        query: str,
        limit: int,
        filters: ConceptFilter | None,
        parent_ids: tuple[int, ...] | None,
        include_embedding: bool,
    ) -> GroundingPlan:
        return GroundingPlan(
            query=query,
            limit=limit,
            constraints=GroundingConstraints(
                parent_ids=parent_ids or None,
                concept_filter=filters,
                max_depth=self._max_depth,
            ),
            tiers=self._build_tier_plan(
                query=query,
                search_space_narrowed=bool(
                    filters and (filters.domains or filters.vocabularies)
                ),
                include_embedding=include_embedding,
            ),
            min_fulltext_overlap=self._min_fulltext_overlap,
        )

    def _grounding_response(
        self, result: dict[str, Any], plan: GroundingPlan, include_embedding: bool
    ) -> dict[str, Any]:
        parent_ids = plan.constraints.parent_ids
        filters = plan.constraints.concept_filter
        embedding_detail = self._embedding_tier_detail(
            result, include_embedding=include_embedding
        )
        response = {
            "results": result["results"],
            "status": result.get("status", "ok" if result["results"] else "no_match"),
            "exhausted_tiers": result.get("exhausted_tiers", []),
            "short_circuited": result.get("short_circuited", False),
            "grounding_explanation": {
                "matched_tier": result["matched_tier"],
                "used_embedding": result["used_embedding"],
                "effective_parent_ids": list(parent_ids)
                if parent_ids is not None
                else [],
                "parent_ids_source": "explicit" if parent_ids is not None else "none",
                "standard_only": bool(filters and filters.require_standard),
                "active_only": bool(filters and filters.require_active),
                "embedding_tier_detail": embedding_detail,
            },
        }
        warnings = list(result.get("warnings", []))
        if embedding_detail:
            warnings.append(embedding_detail)
        if warnings:
            response["warnings"] = warnings
        if truncation := describe_truncation(
            "limit", returned=len(result["results"]), total=result.get("result_count")
        ):
            response["truncation"] = truncation.model_dump(exclude_none=True)
        return response

    def _answer_service(self, parent_ids: tuple[int, ...] | None) -> AnswerGrounding:
        if parent_ids:
            raise GroundworkersError(
                "INVALID_INPUT",
                "Choose either question_concept_id or parent_ids.",
                target="parent_ids",
            )
        if self._answers is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "The vocabulary is not configured."
            )
        return self._answers

    def _embedding_tier_detail(
        self, result: dict[str, Any], *, include_embedding: bool
    ) -> str | None:
        """Why a requested embedding tier did not contribute, if it did not.

        Covers both ways a degraded lexical-only answer can arise, so it is never
        presented as a complete one: the tier was planned but could not encode the
        query, or embedding setup failed and the tier was never planned. A caller
        that turned embeddings off gets neither, since nothing it asked for failed.
        """
        if not include_embedding:
            return None
        return result.get("embedding_tier_detail") or getattr(
            self._graph, "embedding_configuration_error", None
        )

    def _resolve_domain(self, domain: str | None) -> str | None:
        """Canonicalise the requested domain, rejecting one that cannot exist.

        A domain matching no row in the CDM ``domain`` table cannot match any
        concept, so filtering on it returns zero results — indistinguishable
        from a genuine miss. Failing with the valid set is the difference
        between a confusing empty answer and a fixable message.
        """
        if domain is None:
            return None
        canonical = self._graph.canonicalize_domain(domain)
        if canonical is None:
            raise GroundworkersError(
                "INVALID_INPUT",
                self._graph.describe_unknown_domain(domain),
                target="domain_id",
                hint="Loaded domain IDs: " + ", ".join(self._graph.known_domains()),
            )
        return canonical

    def _build_search_constraint(
        self,
        domain: str | None,
        vocabulary_id: str | None,
        *,
        standard_only: bool,
        active_only: bool,
    ) -> ConceptFilter | None:
        """Translate Groundworkers' grounding policy into an omop-alchemy filter.

        Every policy dimension is stated explicitly rather than left to the
        filter's defaults:

        * ``domains`` / ``vocabularies`` narrow the candidate search space.
        * ``require_standard`` restricts *candidate resolution*; result-level
          strictness is reported separately by ``GraphService``, which returns
          ``standard_concept`` and ``classification_concept`` as distinct flags.
        * ``require_active`` drops concepts whose ``invalid_reason`` is set, using
          normalized semantics that treat blank/whitespace as active.
        * ``limit`` is deliberately never set. It would become the ANN ``k`` for the
          embedding resolver and a SQL ``LIMIT`` for the lexical resolvers, changing
          candidate recall and ordering. ``ground_term``'s ``max_candidates`` remains
          the only cap, which is the pre-1.x behaviour.

        Returns ``None`` when no dimension is constrained, so an unconstrained
        request still passes no filter at all to omop-graph.
        """
        domain = self._resolve_domain(domain)
        if not domain and not vocabulary_id and not standard_only and not active_only:
            return None
        return ConceptFilter(
            domains=(domain,) if domain else None,
            vocabularies=(vocabulary_id,) if vocabulary_id else None,
            require_standard=standard_only,
            include_classification=True,
            require_active=active_only,
        )

    def _build_tier_plan(
        self,
        *,
        query: str,
        search_space_narrowed: bool,
        include_embedding: bool = True,
    ) -> tuple[tuple[Any, ...], ...]:
        tiers: list[tuple[Any, ...]] = [
            (ExactLabelResolver(), ExactSynonymResolver()),
            (FullTextResolver(), FullTextSynonymResolver()),
        ]
        if include_embedding and self._graph.embedding_resolver_active:
            tiers.append((self._graph.embedding_resolver(),))

        # Partial matching without a domain/vocabulary constraint runs ILIKE against
        # the full concept table. Only add this tier once the search space is narrowed
        # and the query is short enough to be practical. Standard-only/active-only do
        # not count as narrowing: they are non-selective over the concept table.
        max_partial_query_len = 60
        if search_space_narrowed and len(query) <= max_partial_query_len:
            tiers.append((PartialLabelResolver(), PartialSynonymResolver()))
        return tuple(tiers)


def _validate_grounding_query(query: str, limit: int) -> str:
    stripped = query.strip()
    if not stripped:
        raise ValueError("query must be a non-empty string")
    if limit <= 0:
        raise GroundworkersError(
            "INVALID_INPUT", f"limit must be a positive integer, got {limit}"
        )
    return stripped
