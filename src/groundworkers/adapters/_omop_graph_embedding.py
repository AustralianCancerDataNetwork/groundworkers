"""Temporary omop-graph embedding resolver that skips concepts the CDM lacks.

Upstream target: omop_graph.reasoning.resolvers.EmbeddingResolver. omop-graph
cuts the store's nearest vectors to k before ``kg.concept_views`` drops the
ones its CDM lacks, so absent concepts can empty the tier. Callers depend on
``OmopGraphAdapter.embedding_resolver``; delete this module once omop-graph
backfills past absent concepts itself.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

import numpy as np
from omop_alchemy.cdm.query import ConceptFilter
from omop_emb.backends import EmbeddingBackend
from omop_graph.graph.capabilities.embeddings import EmbeddingModelNotRegisteredError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.matches import LabelMatch, LabelMatchKind
from omop_graph.graph.model.scope import ALL_CONCEPTS
from omop_graph.reasoning.resolvers.resolvers import EmbeddingResolver

from groundworkers.adapters._vocabulary_search import (
    MatchRows,
    concept_ids_in_vocabulary,
    log_dropped_hits,
    nearest_in_vocabulary,
)

logger = logging.getLogger(__name__)


class VocabularyEmbeddingResolver(EmbeddingResolver):
    """omop-graph's embedding resolver, skipping hits the CDM does not hold.

    omop-graph takes the k nearest stored vectors and then keeps only the
    concepts its CDM returns, so vectors for absent concepts use up k and can
    leave the tier empty. This resolver drops them first and searches again
    with a larger k until k real concepts are found or the store runs out.
    """

    def get_matches(
        self,
        kg: KnowledgeGraph,
        query: str,
        concept_filter: ConceptFilter | None = None,
        sort: bool = False,
        limit: int | None = None,
        query_embedding: np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[LabelMatch, ...]:
        if query_embedding is None or not kg.has_embeddings:
            return super().get_matches(
                kg,
                query,
                concept_filter=concept_filter,
                sort=sort,
                limit=limit,
                query_embedding=query_embedding,
                **kwargs,
            )
        scope = concept_filter if concept_filter is not None else ALL_CONCEPTS

        def search(vector: np.ndarray, k: int) -> MatchRows:
            return (kg.nearest_concepts(vector, concept_filter=scope, k=k),)

        try:
            found = nearest_in_vocabulary(
                search,
                query_embedding,
                limit or EmbeddingBackend.DEFAULT_K_NEAREST,
                partial(concept_ids_in_vocabulary, kg.session_factory),
            )
        except EmbeddingModelNotRegisteredError as error:
            logger.info(error)
            return ()
        log_dropped_hits("concept_ground", found.dropped)
        concept_ids = tuple(match.concept_id for match in found.rows[0])
        if not concept_ids:
            return ()
        return tuple(
            LabelMatch(
                input_query=query,
                matched_concept_label=view.concept_name,
                matched_concept_id=int(view.concept_id),
                match_kind=LabelMatchKind.EMBEDDING,
                is_standard=view.standard_concept,
                is_active=view.is_active,
                synonym=False,
            )
            for view in kg.concept_views(concept_ids=concept_ids, sort=sort)
        )
