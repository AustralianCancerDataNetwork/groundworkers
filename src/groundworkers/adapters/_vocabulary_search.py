"""Nearest-concept search that skips concepts missing from the served CDM.

An embedding store can hold vectors for concepts the CDM lacks, for example a
delta vocabulary embedded once and shipped to sites that never install it.
Both embedding adapters search through ``nearest_in_vocabulary``: the
``OmopEmbAdapter`` tools and the omop-graph grounding tier.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from omop_emb import NearestConceptMatch
from sqlalchemy.orm import Session

from groundworkers.base.errors import GroundworkersError

logger = logging.getLogger(__name__)

MatchRows = tuple[tuple[NearestConceptMatch, ...], ...]
NearestSearch = Callable[[np.ndarray, int], MatchRows]
KnownConceptIds = Callable[[tuple[int, ...]], set[int]]

# Largest k a vocabulary backfill re-search asks for. A search whose first page
# lost slots to concepts missing from the CDM is repeated with k grown by
# _VOCABULARY_FETCH_GROWTH until it fills or reaches this cap.
VOCABULARY_FETCH_CAP = 1000
_VOCABULARY_FETCH_GROWTH = 4
# Bound on concept ids per IN list, below PostgreSQL's 65,535 bind parameters.
_VOCABULARY_LOOKUP_CHUNK = 10_000


@dataclass(frozen=True)
class VocabularySearch:
    """Nearest-concept rows restricted to concepts in the CDM ``concept`` table.

    ``dropped`` holds, per query row, the hits removed because the CDM lacks
    them: those ranked ahead of the row's last kept slot, so each one displaced
    a real concept from the requested k.
    """

    rows: MatchRows
    dropped: MatchRows


def concept_ids_in_vocabulary(
    session_factory: Callable[[], Session], concept_ids: tuple[int, ...]
) -> set[int]:
    """Return the subset of ``concept_ids`` present in the CDM ``concept`` table."""

    from omop_alchemy.cdm.model.vocabulary import Concept
    from sqlalchemy import select

    found: set[int] = set()
    try:
        with session_factory() as session:
            for start in range(0, len(concept_ids), _VOCABULARY_LOOKUP_CHUNK):
                chunk = concept_ids[start : start + _VOCABULARY_LOOKUP_CHUNK]
                found.update(
                    int(concept_id)
                    for concept_id in session.scalars(
                        select(Concept.concept_id).where(Concept.concept_id.in_(chunk))
                    )
                )
    except Exception as exc:
        raise GroundworkersError(
            "BACKEND_UNAVAIL",
            "The vocabulary could not be checked for the embedding hits.",
        ) from exc
    return found


def nearest_in_vocabulary(
    search: NearestSearch,
    query_embedding: np.ndarray,
    k: int,
    known_concept_ids: KnownConceptIds | None,
) -> VocabularySearch:
    """Run a k-nearest search that skips hits missing from the CDM.

    An embedding store can hold vectors for concepts the served CDM lacks, for
    example a delta vocabulary embedded once and shipped to sites that never
    install it. Those hits are dropped and, where they cost a slot, the search
    is repeated for the affected rows with a larger k (up to
    ``VOCABULARY_FETCH_CAP``) so a row still reaches k real hits when k exist.
    Kept hits keep their order and fields. Each page needs one batched id
    lookup, and only ids not already checked are looked up.

    With ``known_concept_ids=None`` the search runs once and is returned as is.
    """

    count = len(query_embedding)
    if known_concept_ids is None:
        return VocabularySearch(search(query_embedding, k), ((),) * count)

    rows = list(_aligned(search(query_embedding, k), count))
    kept: list[tuple[NearestConceptMatch, ...]] = [()] * count
    dropped: list[tuple[NearestConceptMatch, ...]] = [()] * count
    known: set[int] = set()
    checked: set[int] = set()
    pending = list(range(count))
    fetch_k = k
    cap = max(k, VOCABULARY_FETCH_CAP)
    while True:
        unchecked = {hit.concept_id for index in pending for hit in rows[index]} - checked
        if unchecked:
            known |= known_concept_ids(tuple(sorted(unchecked)))
            checked |= unchecked
        refetch = []
        for index in pending:
            kept[index], dropped[index] = _cut_to_known(rows[index], k, known)
            if dropped[index] and len(kept[index]) < k and len(rows[index]) >= fetch_k:
                refetch.append(index)
        if not refetch or fetch_k >= cap:
            break
        fetch_k = min(cap, fetch_k * _VOCABULARY_FETCH_GROWTH)
        vectors = query_embedding if len(refetch) == count else query_embedding[refetch]
        for index, row in zip(
            refetch, _aligned(search(vectors, fetch_k), len(refetch)), strict=True
        ):
            rows[index] = row
        pending = refetch
    return VocabularySearch(tuple(kept), tuple(dropped))


def _aligned(rows: MatchRows | None, count: int) -> MatchRows:
    if not rows:
        return ((),) * count
    if len(rows) != count:
        raise GroundworkersError(
            "BACKEND_UNAVAIL", "The embedding index returned misaligned batch results."
        )
    return rows


def _cut_to_known(
    row: tuple[NearestConceptMatch, ...], k: int, known: set[int]
) -> tuple[tuple[NearestConceptMatch, ...], tuple[NearestConceptMatch, ...]]:
    kept: list[NearestConceptMatch] = []
    dropped: list[NearestConceptMatch] = []
    for hit in row:
        if len(kept) >= k:
            break
        (kept if hit.concept_id in known else dropped).append(hit)
    return tuple(kept), tuple(dropped)


def log_dropped_hits(operation: str, dropped: MatchRows) -> None:
    """Log, once per call, how many hits the CDM lacked and their vocabularies."""

    hits = [hit for row in dropped for hit in row]
    if hits:
        logger.info(
            "%s dropped %d embedding hits not in the CDM concept table; vocabulary_ids=%s",
            operation,
            len(hits),
            sorted({str(hit.vocabulary_id) for hit in hits}),
        )
