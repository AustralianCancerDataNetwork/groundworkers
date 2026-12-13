from __future__ import annotations

import logging
from time import perf_counter
from typing import Annotated, Any

from pydantic import Field

from groundworkers.base.ancestry import PositiveConceptId
from groundworkers.base.errors import GroundworkersError, short_log_text
from groundworkers.base.params import ResultLimit
from groundworkers.base.replies import ToolReply, fit_search_reply
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.grounding import ConceptGroundingService
from groundworkers.toolsets import Toolset

logger = logging.getLogger(__name__)


class GroundReply(ToolReply):
    query: str
    results: list[dict[str, Any]]
    review_candidates: list[dict[str, Any]] | None = None
    grounding_explanation: dict[str, Any]
    exhausted_tiers: list[str]
    short_circuited: bool


def _shape_question_reply(result: dict[str, Any], question_concept_id: int) -> None:
    explanation = result["grounding_explanation"]
    if explanation.get("reason") == "unknown_question":
        raise GroundworkersError(
            "NOT_FOUND",
            f"Question concept {question_concept_id} was not found.",
            target="question_concept_id",
            hint="Use the concept ID of a question in the loaded vocabulary.",
        )
    result["status"] = explanation.pop("answer_status")
    if result["status"] == "no_match" and result["results"]:
        result["review_candidates"] = result["results"]
        result["results"] = []
    result["exhausted_tiers"] = []
    result["short_circuited"] = False
    if detail := explanation.get("embedding_tier_detail"):
        result["warnings"] = [detail]


def register_resolver_tools(
    server: GroundworkersMCPServer, grounding_service: ConceptGroundingService
) -> None:
    @server.tool(
        "concept_ground",
        toolsets=(Toolset.SEARCH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=GroundReply,
    )
    async def concept_ground(
        query: Annotated[str, Field(description="Source term or answer text or code.")],
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 25,
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Filter by vocabulary ID.")
        ] = None,
        parent_ids: Annotated[
            list[PositiveConceptId] | None,
            Field(description="Restrict to descendants of these IDs."),
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Limit question-scoped answers to S or C concepts.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
        include_embedding: Annotated[bool, Field(description="Use embeddings.")] = True,
        question_concept_id: Annotated[
            PositiveConceptId | None,
            Field(description="Restrict to this question's Has Answer list."),
        ] = None,
    ) -> dict[str, Any]:
        """Ground a term to a ranked shortlist when you need less context than concept_candidate_bundle.

        Exact hits take priority. Otherwise lexical and embedding hits are interleaved.
        separation is graph distance from a non-standard match to its standard target.
        Empty results under parent_ids are evidence of absence. Look up unit symbols by
        concept_code first. Up to 50 results. If cut to fit, see truncation.
        For free text, vocabulary_id filters sources before mapping."""
        stripped = query.strip()
        log_query = short_log_text(stripped)
        started = perf_counter()
        logger.info(
            "concept_ground tool start query=%r limit=%d domain_id=%r vocabulary_id=%r "
            "parent_ids=%s standard_only=%s active_only=%s include_embedding=%s question_concept_id=%s",
            log_query,
            limit,
            domain_id,
            vocabulary_id,
            parent_ids,
            standard_only,
            active_only,
            include_embedding,
            question_concept_id,
        )
        try:
            if not stripped:
                raise GroundworkersError(
                    "INVALID_INPUT", "query must be non-empty.", target="query"
                )
            if standard_only and question_concept_id is None:
                raise GroundworkersError(
                    "INVALID_INPUT",
                    "standard_only applies only to question-scoped answers.",
                    target="standard_only",
                    hint="Omit standard_only for open-vocabulary grounding.",
                )
            result = await grounding_service.async_ground(
                stripped,
                limit=limit,
                domain=domain_id,
                vocabulary_id=vocabulary_id,
                parent_ids=tuple(parent_ids) if parent_ids else None,
                standard_only=standard_only,
                active_only=active_only,
                include_embedding=include_embedding,
                question_concept_id=question_concept_id,
            )
            if question_concept_id is not None:
                _shape_question_reply(result, question_concept_id)
            result["query"] = stripped
            reply = fit_search_reply(result, "review_candidates", "results")
        except GroundworkersError as exc:
            logger.warning(
                "concept_ground tool failed query=%r duration_ms=%.1f code=%s message=%s",
                log_query,
                (perf_counter() - started) * 1000,
                exc.code,
                short_log_text(exc.message),
            )
            raise
        logger.info(
            "concept_ground tool done query=%r duration_ms=%.1f status=%s result_count=%d "
            "tiers=%s short_circuited=%s",
            log_query,
            (perf_counter() - started) * 1000,
            reply["status"],
            len(reply["results"]),
            reply["exhausted_tiers"],
            reply["short_circuited"],
        )
        return reply
