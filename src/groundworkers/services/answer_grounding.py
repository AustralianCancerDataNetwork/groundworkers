"""Ground text against the vocabulary answers to a single question."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from omop_alchemy.cdm.query import ConceptFilter

from groundworkers.adapters.omop_emb import OmopEmbAdapter
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.workers import run_blocking
from groundworkers.services.vocab import VocabService, VocabularyTerm


@dataclass(frozen=True)
class AnswerMatch:
    candidates: tuple[VocabularyTerm, ...] = ()
    status: Literal["ok", "ambiguous", "no_match"] = "no_match"
    reason: str | None = None
    match_step: str | None = None
    reason_detail: str | None = None
    eligible_answer_count: int = 0

    @property
    def concept_ids(self) -> tuple[int, ...]:
        return tuple(term.concept["concept_id"] for term in self.candidates)

    def response(
        self,
        *,
        question_concept_id: int,
        limit: int,
        filters: ConceptFilter,
        scores: dict[int, float],
        embedding_detail: str | None,
    ) -> dict[str, Any]:
        # The vocabulary supplies ID order. Python sorting preserves it on ties,
        # including when no vectors were available.
        ranked = sorted(
            self.candidates,
            key=lambda term: -scores.get(term.concept["concept_id"], float("-inf")),
        )
        explanation = {
            "matched_tier": None,
            "used_embedding": bool(scores),
            "effective_parent_ids": [],
            "parent_ids_source": "none",
            "standard_only": filters.require_standard,
            "active_only": filters.require_active,
            "embedding_tier_detail": embedding_detail,
            "question_concept_id": question_concept_id,
            "answer_status": self.status,
            "reason": self.reason,
            "match_step": self.match_step,
            "eligible_answer_count": self.eligible_answer_count,
        }
        if self.reason_detail is not None:
            explanation["reason_detail"] = self.reason_detail
        return {
            "results": [term.concept for term in ranked[:limit]],
            "grounding_explanation": explanation,
        }


class AnswerGrounding:
    """Resolve a question's answer, with optional ranking of review candidates."""

    def __init__(self, vocab: VocabService, embeddings: OmopEmbAdapter | None) -> None:
        self._vocab = vocab
        self._embeddings = embeddings

    def ground(
        self,
        query: str,
        question_concept_id: int,
        filters: ConceptFilter,
        limit: int,
        include_embedding: bool,
    ) -> dict[str, Any]:
        answer = _match_answer(self._vocab, question_concept_id, query, filters)
        scores, detail = {}, None
        if ranker := self._ranker(answer, include_embedding):
            try:
                scores = ranker.score_concept_vectors(query, answer.concept_ids)
            except GroundworkersError as exc:
                detail = exc.message
        return answer.response(
            question_concept_id=question_concept_id,
            limit=limit,
            filters=filters,
            scores=scores,
            embedding_detail=detail,
        )

    async def async_ground(
        self,
        query: str,
        question_concept_id: int,
        filters: ConceptFilter,
        limit: int,
        include_embedding: bool,
    ) -> dict[str, Any]:
        answer = await run_blocking(_match_answer, self._vocab, question_concept_id, query, filters)
        scores, detail = {}, None
        if ranker := self._ranker(answer, include_embedding):
            try:
                scores = await ranker.async_score_concept_vectors(
                    query, answer.concept_ids
                )
            except GroundworkersError as exc:
                detail = exc.message
        return answer.response(
            question_concept_id=question_concept_id,
            limit=limit,
            filters=filters,
            scores=scores,
            embedding_detail=detail,
        )

    def _ranker(
        self, answer: AnswerMatch, include_embedding: bool
    ) -> OmopEmbAdapter | None:
        if (
            include_embedding
            and len(answer.candidates) > 1
            and self._embeddings is not None
            and self._embeddings.has_model_backend()
        ):
            return self._embeddings
        return None


def _match_answer(
    vocab: VocabService, question_concept_id: int, query: str, filters: ConceptFilter
) -> AnswerMatch:
    if not 1 <= question_concept_id <= MAX_OMOP_CONCEPT_ID:
        raise GroundworkersError(
            "INVALID_INPUT", "question_concept_id must be a positive OMOP ID."
        )
    ids = vocab.question_answer_concept_ids(question_concept_id)
    if ids is None:
        return AnswerMatch(reason="unknown_question")
    if not ids:
        return AnswerMatch(reason="no_answer_list")

    match = vocab.match_within(query, replace(filters, concept_ids=tuple(sorted(ids))))
    if not match.eligible_terms:
        detail = (
            "No answer-list members are present in the vocabulary."
            if filters.is_empty()
            else "No answer-list members satisfy the requested filters."
        )
        return AnswerMatch(reason="no_matching_answer", reason_detail=detail)

    if not match.matched_terms:
        return AnswerMatch(
            tuple(match.eligible_terms),
            reason="no_matching_answer",
            eligible_answer_count=len(match.eligible_terms),
        )
    return AnswerMatch(
        tuple(match.matched_terms),
        status="ok" if len(match.matched_terms) == 1 else "ambiguous",
        match_step=match.step,
        eligible_answer_count=len(match.eligible_terms),
    )
