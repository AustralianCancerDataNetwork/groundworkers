"""The embedding grounding tier skips vectors for concepts the CDM lacks."""

from __future__ import annotations

from groundworkers.adapters._omop_graph_embedding import VocabularyEmbeddingResolver
from tests.support.ghost_graph import QUERY_EMBEDDING, GhostGraph, ghosts, match


def test_tier_finds_real_concepts_behind_a_page_of_ghosts() -> None:
    # The reported case: the ten nearest vectors all belong to a delta
    # vocabulary the CDM lacks, so omop-graph's own resolver returned nothing.
    graph = GhostGraph(
        [*ghosts(10), match(36526642), match(37474336)], {36526642, 37474336}
    )

    matches = VocabularyEmbeddingResolver().get_matches(
        graph, "ALK rearrangement in lung cancer", query_embedding=QUERY_EMBEDDING
    )

    assert [m.matched_concept_id for m in matches] == [36526642, 37474336]
    assert graph.ks == [10, 40]


def test_ghost_free_store_needs_one_search() -> None:
    graph = GhostGraph([match(1), match(2), match(3)], {1, 2, 3})

    matches = VocabularyEmbeddingResolver().get_matches(
        graph, "query", limit=2, query_embedding=QUERY_EMBEDDING
    )

    assert [m.matched_concept_id for m in matches] == [1, 2]
    assert graph.ks == [2]
