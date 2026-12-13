"""A knowledge graph double whose embedding store holds concepts the CDM lacks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

QUERY_EMBEDDING = np.zeros((1, 3))


def match(concept_id: int, vocabulary_id: str = "SNOMED") -> SimpleNamespace:
    return SimpleNamespace(concept_id=concept_id, vocabulary_id=vocabulary_id)


def ghosts(count: int) -> list[SimpleNamespace]:
    """Nearest matches for ``count`` concepts that are absent from the CDM."""
    return [match(9000 + index, "SNOMED CAP") for index in range(count)]


class _ConceptSession:
    """Answers the CDM ``concept`` id lookup with the graph's real ids."""

    def __init__(self, concept_ids: set[int]) -> None:
        self._concept_ids = concept_ids

    def __enter__(self) -> _ConceptSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def scalars(self, _statement: object) -> list[int]:
        return sorted(self._concept_ids)


class GhostGraph:
    """Returns the first k of ``ranking`` and knows only ``real_ids`` in its CDM."""

    has_embeddings = True

    def __init__(self, ranking: list[SimpleNamespace], real_ids: set[int]) -> None:
        self.ranking = ranking
        self.real_ids = real_ids
        self.ks: list[int] = []

    def session_factory(self) -> _ConceptSession:
        return _ConceptSession(self.real_ids)

    def nearest_concepts(self, _vector, *, concept_filter, k):
        self.ks.append(k)
        return tuple(self.ranking[:k])

    def concept_views(self, concept_ids, sort):
        return tuple(
            SimpleNamespace(
                concept_id=concept_id,
                concept_name=f"Concept {concept_id}",
                standard_concept=True,
                is_active=True,
            )
            for concept_id in concept_ids
            if concept_id in self.real_ids
        )
