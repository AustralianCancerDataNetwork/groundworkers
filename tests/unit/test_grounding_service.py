from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from omop_alchemy.cdm.query import ConceptFilter
from omop_graph.reasoning.grounding import GroundingConstraints
from omop_graph.reasoning.resolvers.resolvers import (
    ExactLabelResolver,
    FullTextResolver,
)

from groundworkers.adapters._omop_graph_embedding import VocabularyEmbeddingResolver
from groundworkers.services.graph import GraphService, GroundingPlan
from groundworkers.services.grounding import ConceptGroundingService


@pytest.mark.parametrize("fts_available", [True, False])
@pytest.mark.parametrize("async_search", [True, False])
def test_grounding_interleaves_ranked_channels_and_preserves_standard_targets(
    fts_available, async_search, caplog
):
    def hit(concept_id, name, kind, score, embedding_score=None):
        return {
            "concept_id": concept_id,
            "concept_name": name,
            "match_kind": kind,
            "total_score": score,
            "matched_label": name,
            "relevance": score,
            "parsimony_penalty": 0.0,
            "broadness_bonus": 0.0,
            "embedding_score": embedding_score,
            "separation": 0,
            "standardized_from": None,
        }

    fulltext = hit(1, "Infectious bronchitis virus Conn-42 Ab", "FULLTEXT", 0.44)
    embedding = hit(2, "Beta-amyloid 1-42", "EMBEDDING_NEAREST", 0.82, 0.82)
    adapter = Mock()
    tiers = [[], [fulltext], [embedding, fulltext]]
    adapter.run_ground_tier.side_effect = tiers
    adapter.async_run_ground_tier = AsyncMock(side_effect=tiers)
    adapter.concept_views.side_effect = lambda ids: {
        cid: {
            "concept_id": cid,
            "concept_name": row["concept_name"],
            "domain_id": "Measurement",
            "vocabulary_id": "LOINC",
            "standard_concept": True,
            "is_active": True,
        }
        for cid, row in [(1, fulltext), (2, embedding)]
        if cid in ids
    }
    vocab = Mock(fts_available=fts_available)
    vocab.navigate_to_standard.return_value = []
    graph = GraphService(adapter, vocab=vocab)
    plan = GroundingPlan(
        "AB-42",
        5,
        GroundingConstraints(
            parent_ids=None,
            concept_filter=ConceptFilter(
                vocabularies=("ICD10CM",), require_active=True
            ),
        ),
        (
            (ExactLabelResolver(),),
            (FullTextResolver(),),
            (VocabularyEmbeddingResolver(),),
        ),
    )

    with caplog.at_level("INFO", logger="groundworkers.services.graph"):
        result = (
            asyncio.run(graph.async_ground_with_plan(plan))
            if async_search
            else graph.ground_with_plan(plan)
        )

    lexical = "fulltext" if fts_available else "normalized"
    assert result["exhausted_tiers"] == ["exact", lexical, "embedding"]
    assert result["short_circuited"] is False
    assert [
        (row["concept_id"], row["tier"], row["vocabulary_id"])
        for row in result["results"]
    ] == [
        (1, lexical, "LOINC"),
        (2, "embedding", "LOINC"),
    ]
    tier_logs = [
        record
        for record in caplog.records
        if record.msg.startswith("concept_ground tier done")
    ]
    assert [record.args[1] for record in tier_logs] == ["exact", lexical, "embedding"]
    assert [record.args[3:] for record in tier_logs] == [(0, 0), (1, 1), (2, 2)]
    assert all(record.args[2] >= 0 for record in tier_logs)


class StubOmopGraphAdapter:
    """Minimal stand-in for OmopGraphAdapter, exposing only the members that
    GraphService delegates to. Used to exercise the real GraphService façade."""

    def __init__(
        self,
        *,
        embedding_resolver_active: bool = False,
    ) -> None:
        self._embedding_resolver_active = embedding_resolver_active
        self.calls: list[tuple[str, object]] = []

    def embedding_resolver(self) -> VocabularyEmbeddingResolver:
        return VocabularyEmbeddingResolver()

    def canonicalize_domain(self, domain: str | None) -> str | None:
        self.calls.append(("canonicalize_domain", domain))
        return "Condition" if domain == "condition" else domain

    @property
    def embedding_resolver_active(self) -> bool:
        return self._embedding_resolver_active

    def run_ground_tier(self, _tier, _query, *, constraints, limit):
        self.calls.append(
            ("run_ground_tier", {"constraints": constraints, "limit": limit})
        )
        return [
            {
                "concept_id": 201826,
                "concept_name": "Type 2 diabetes mellitus",
                "match_kind": "EXACT",
                "matched_label": "diabetes",
                "total_score": 1.0,
                "relevance": 1.0,
                "parsimony_penalty": 0.0,
                "broadness_bonus": 0.0,
                "embedding_score": 0.95 if self._embedding_resolver_active else None,
                "separation": 0,
                "standardized_from": None,
            }
        ]

    def concept_views(self, concept_ids):
        self.calls.append(("concept_views", tuple(concept_ids)))
        return {
            201826: {
                "concept_id": 201826,
                "concept_name": "Type 2 diabetes mellitus",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "concept_class_id": "Clinical Finding",
                # omop-graph >= 2.1 reports the two flags separately.
                "standard_concept": True,
                "classification_concept": False,
                "is_active": True,
            }
        }


class StubGraphAdapter:
    def __init__(self, *, embedding_resolver_active: bool = False) -> None:
        self.embedding_resolver_active = embedding_resolver_active
        self.calls: list[tuple[str, object]] = []

    def embedding_resolver(self) -> VocabularyEmbeddingResolver:
        return VocabularyEmbeddingResolver()

    def canonicalize_domain(self, domain: str | None) -> str | None:
        self.calls.append(("canonicalize_domain", domain))
        if domain == "condition":
            return "Condition"
        return domain

    def ground_with_plan(self, request) -> dict:
        self.calls.append(("ground_with_plan", request))
        return {
            "results": [{"concept_id": 201826, "match_kind": "EXACT"}],
            "matched_tier": "EXACT",
            "used_embedding": self.embedding_resolver_active,
        }


def _request_from_calls(adapter: StubGraphAdapter):
    for name, payload in adapter.calls:
        if name == "ground_with_plan":
            return payload
    raise AssertionError("ground_with_plan was not called")


def _run_ground_tier_call(adapter: StubOmopGraphAdapter):
    for name, payload in adapter.calls:
        if name == "run_ground_tier":
            return payload
    raise AssertionError("run_ground_tier was not called")


def test_grounding_service_builds_plan_with_explicit_parent_ids() -> None:
    adapter = StubGraphAdapter(embedding_resolver_active=False)
    service = ConceptGroundingService(adapter, min_fulltext_overlap=0.25)

    result = service.ground(
        "diabetes",
        limit=5,
        domain="condition",
        vocabulary_id="SNOMED",
        parent_ids=(4002649,),
    )

    request = _request_from_calls(adapter)

    assert request.query == "diabetes"
    assert request.limit == 5
    assert request.constraints.parent_ids == (4002649,)
    assert request.constraints.concept_filter.domains == ("Condition",)
    assert request.constraints.concept_filter.vocabularies == ("SNOMED",)
    assert request.min_fulltext_overlap == 0.25
    assert [
        tuple(type(resolver).__name__ for resolver in tier) for tier in request.tiers
    ] == [
        ("ExactLabelResolver", "ExactSynonymResolver"),
        ("FullTextResolver", "FullTextSynonymResolver"),
        ("PartialLabelResolver", "PartialSynonymResolver"),
    ]
    assert result["grounding_explanation"] == {
        "matched_tier": "EXACT",
        "used_embedding": False,
        "effective_parent_ids": [4002649],
        "parent_ids_source": "explicit",
        "standard_only": False,
        "active_only": False,
        "embedding_tier_detail": None,
    }


def test_grounding_service_includes_embedding_tier_when_adapter_is_embedding_active() -> (
    None
):
    adapter = StubGraphAdapter(embedding_resolver_active=True)
    service = ConceptGroundingService(adapter)

    service.ground(
        "diabetes",
        limit=5,
        domain="Condition",
        vocabulary_id=None,
        parent_ids=(4002649,),
    )

    request = _request_from_calls(adapter)

    assert [
        tuple(type(resolver).__name__ for resolver in tier) for tier in request.tiers
    ] == [
        ("ExactLabelResolver", "ExactSynonymResolver"),
        ("FullTextResolver", "FullTextSynonymResolver"),
        ("VocabularyEmbeddingResolver",),
        ("PartialLabelResolver", "PartialSynonymResolver"),
    ]


def test_grounding_service_without_parent_ids_uses_parentless_grounding() -> None:
    adapter = StubGraphAdapter()
    service = ConceptGroundingService(adapter)

    result = service.ground(
        "diabetes",
        limit=5,
        domain="Condition",
        vocabulary_id=None,
        parent_ids=None,
    )

    request = _request_from_calls(adapter)

    assert request.constraints.parent_ids is None
    assert result["grounding_explanation"]["effective_parent_ids"] == []
    assert result["grounding_explanation"]["parent_ids_source"] == "none"


def test_grounding_service_works_through_real_graph_service_facade() -> None:
    # Regression guard for the adapter -> GraphService seam. app.build_services wires
    # ConceptGroundingService around a *real* GraphService, so GraphService must expose
    # canonicalize_domain / embedding_resolver_active / ground_with_plan by delegating
    # to the adapter. The other tests inject a duck-typed stub as `graph` directly,
    # which silently masks a missing delegation (the real cause of the grounding outage
    # found in review). This test fails with AttributeError if any delegation is dropped.
    adapter = StubOmopGraphAdapter(embedding_resolver_active=True)
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground(
        "diabetes",
        limit=5,
        domain="condition",
        vocabulary_id="SNOMED",
        parent_ids=(4002649,),
    )

    # domain canonicalization was delegated through the façade to the adapter
    assert ("canonicalize_domain", "condition") in adapter.calls
    call = _run_ground_tier_call(adapter)
    assert call["constraints"].concept_filter.domains == ("Condition",)
    # the embedding tier was selected via the delegated embedding_resolver_active property
    assert result["grounding_explanation"]["used_embedding"] is True
    assert result["results"][0]["concept_id"] == 201826
    assert result["results"][0]["match_kind"] == "EXACT"
