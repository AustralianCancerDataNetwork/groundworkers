"""R4 — omop-graph 2.x constraint translation and strict concept flags.

Covers the boundary that replaced omop-graph 1.x's deleted concept search
constraint with ``omop_alchemy.cdm.query.ConceptFilter``, the tier plan, and the strict
standard/classification contract. From omop-graph 2.1 the concept view reports
``standard_concept`` and ``classification_concept`` as separate strict flags, so
Groundworkers no longer reads the raw OMOP flag from the CDM engine itself.
"""

from __future__ import annotations

import pytest
from omop_alchemy.cdm.model import normalised_flag
from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import create_engine

from groundworkers.adapters._omop_graph_embedding import VocabularyEmbeddingResolver
from groundworkers.adapters.omop_graph import EmbeddingTierUnavailable, OmopGraphAdapter
from groundworkers.base.errors import GroundworkersError
from groundworkers.services.graph import GraphService
from groundworkers.services.grounding import ConceptGroundingService
from tests.support.ghost_graph import QUERY_EMBEDDING, GhostGraph, ghosts

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class RecordingGraph:
    """Duck-typed GraphService recording the plan it is asked to execute."""

    def __init__(self, *, embedding_resolver_active: bool = False) -> None:
        self.embedding_resolver_active = embedding_resolver_active
        self.plans: list[object] = []

    def embedding_resolver(self) -> VocabularyEmbeddingResolver:
        return VocabularyEmbeddingResolver()

    def canonicalize_domain(self, domain: str | None) -> str | None:
        if domain is None:
            return None
        known = ("Condition", "Procedure", "Drug", "Measurement", "Device", "Observation")
        lowered = domain.lower()
        return next((k for k in known if k.lower() == lowered), domain)

    def ground_with_plan(self, plan) -> dict:
        self.plans.append(plan)
        return {"results": [], "matched_tier": None, "used_embedding": False}


def _constraint_for(**kwargs) -> ConceptFilter | None:
    """Run one ground() call and return the ConceptFilter it built."""
    graph = RecordingGraph()
    service = ConceptGroundingService(graph)
    call = {"limit": 5, "domain": None, "vocabulary_id": None, **kwargs}
    service.ground("diabetes", **call)
    return graph.plans[0].constraints.concept_filter


def _tier_names(graph: RecordingGraph) -> list[tuple[str, ...]]:
    return [
        tuple(type(resolver).__name__ for resolver in tier)
        for tier in graph.plans[0].tiers
    ]


# ---------------------------------------------------------------------------
# Constraint construction
# ---------------------------------------------------------------------------


def test_unconstrained_request_passes_no_filter() -> None:
    # The 0.x code passed no constraint object at all when nothing was set. Keep
    # that: an empty ConceptFilter would still change the resolver code paths.
    assert _constraint_for() is None


def test_domain_only_filter() -> None:
    constraint = _constraint_for(domain="condition")

    assert isinstance(constraint, ConceptFilter)
    assert constraint.domains == ("Condition",)  # canonicalized
    assert constraint.vocabularies is None


def test_vocabulary_only_filter() -> None:
    constraint = _constraint_for(vocabulary_id="SNOMED")

    assert constraint is not None
    assert constraint.domains is None
    assert constraint.vocabularies == ("SNOMED",)


def test_combined_domain_and_vocabulary_filter() -> None:
    constraint = _constraint_for(domain="Condition", vocabulary_id="SNOMED")

    assert constraint is not None
    assert constraint.domains == ("Condition",)
    assert constraint.vocabularies == ("SNOMED",)


def test_default_policy_does_not_require_standard_or_active() -> None:
    # Baseline guard: ConceptFilter added require_standard/require_active, which the
    # removed 1.x constraint type had no equivalent for. Defaulting either to True
    # would silently change which candidates resolve.
    constraint = _constraint_for(domain="Condition")

    assert constraint is not None
    assert constraint.require_standard is False
    assert constraint.require_active is False


def test_standard_only_and_active_only_are_translated_explicitly() -> None:
    constraint = _constraint_for(
        domain="Condition", standard_only=True, active_only=True
    )

    assert constraint is not None
    assert constraint.require_standard is True
    assert constraint.require_active is True


def test_active_policy_alone_still_builds_a_filter() -> None:
    constraint = _constraint_for(active_only=True)

    assert constraint is not None
    assert constraint.domains is None
    assert constraint.vocabularies is None
    assert constraint.require_active is True


def test_candidate_limit_is_never_pushed_into_the_filter() -> None:
    # ConceptFilter.limit becomes the ANN k for the embedding resolver and a SQL
    # LIMIT for the lexical resolvers. Setting it would change candidate recall and
    # ordering; ground_term's max_candidates stays the only cap.
    for kwargs in ({}, {"domain": "Condition"}, {"active_only": True}):
        constraint = _constraint_for(**kwargs)
        if constraint is not None:
            assert constraint.limit is None


def test_result_limit_is_still_passed_to_the_plan() -> None:
    graph = RecordingGraph()
    ConceptGroundingService(graph).ground(
        "diabetes", limit=7, domain=None, vocabulary_id=None
    )

    assert graph.plans[0].limit == 7


@pytest.mark.parametrize("limit", [0, -1, -10])
def test_non_positive_limit_is_rejected_before_constructing_a_filter(limit: int) -> None:
    graph = RecordingGraph()
    service = ConceptGroundingService(graph)

    with pytest.raises(GroundworkersError) as excinfo:
        service.ground("diabetes", limit=limit, domain="Condition", vocabulary_id=None)

    assert excinfo.value.code == "INVALID_INPUT"
    assert str(limit) in excinfo.value.message
    # Rejected at the Groundworkers boundary, not by another package's dataclass.
    assert graph.plans == []


def test_concept_filter_itself_rejects_a_non_positive_limit() -> None:
    # Contract check on the upstream type the guard above protects against.
    with pytest.raises(ValueError):
        ConceptFilter(limit=0)


def test_empty_parent_ids_is_treated_as_omitted() -> None:
    graph = RecordingGraph()
    result = ConceptGroundingService(graph).ground(
        "diabetes", limit=5, domain=None, vocabulary_id=None, parent_ids=()
    )
    assert graph.plans[0].constraints.parent_ids is None
    explanation = result["grounding_explanation"]
    assert explanation["parent_ids_source"] == "none"
    assert "eligible_answer_count" not in explanation


def test_blank_query_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConceptGroundingService(RecordingGraph()).ground(
            "   ", limit=5, domain=None, vocabulary_id=None
        )


# ---------------------------------------------------------------------------
# Tier plan
# ---------------------------------------------------------------------------


def test_tier_plan_is_lexical_only_when_embedding_is_unavailable() -> None:
    graph = RecordingGraph(embedding_resolver_active=False)
    ConceptGroundingService(graph).ground(
        "diabetes", limit=5, domain="Condition", vocabulary_id=None
    )

    assert _tier_names(graph) == [
        ("ExactLabelResolver", "ExactSynonymResolver"),
        ("FullTextResolver", "FullTextSynonymResolver"),
        ("PartialLabelResolver", "PartialSynonymResolver"),
    ]


def test_tier_plan_adds_embedding_tier_before_partial_when_active() -> None:
    graph = RecordingGraph(embedding_resolver_active=True)
    ConceptGroundingService(graph).ground(
        "diabetes", limit=5, domain="Condition", vocabulary_id=None
    )

    assert _tier_names(graph) == [
        ("ExactLabelResolver", "ExactSynonymResolver"),
        ("FullTextResolver", "FullTextSynonymResolver"),
        ("VocabularyEmbeddingResolver",),
        ("PartialLabelResolver", "PartialSynonymResolver"),
    ]


def test_partial_tier_is_withheld_when_the_search_space_is_not_narrowed() -> None:
    graph = RecordingGraph()
    ConceptGroundingService(graph).ground(
        "diabetes", limit=5, domain=None, vocabulary_id=None
    )

    assert ("PartialLabelResolver", "PartialSynonymResolver") not in _tier_names(graph)


def test_standard_only_does_not_count_as_narrowing_for_the_partial_tier() -> None:
    # require_standard/require_active are non-selective over the concept table, so
    # they must not unlock a full-table ILIKE scan the way a domain filter does.
    graph = RecordingGraph()
    ConceptGroundingService(graph).ground(
        "diabetes",
        limit=5,
        domain=None,
        vocabulary_id=None,
        standard_only=True,
        active_only=True,
    )

    assert ("PartialLabelResolver", "PartialSynonymResolver") not in _tier_names(graph)


def test_partial_tier_is_withheld_for_long_queries() -> None:
    graph = RecordingGraph()
    ConceptGroundingService(graph).ground(
        "x" * 61, limit=5, domain="Condition", vocabulary_id=None
    )

    assert ("PartialLabelResolver", "PartialSynonymResolver") not in _tier_names(graph)


def test_explanation_reports_the_applied_policy() -> None:
    graph = RecordingGraph()
    result = ConceptGroundingService(graph).ground(
        "diabetes",
        limit=5,
        domain=None,
        vocabulary_id=None,
        standard_only=True,
        active_only=False,
    )

    explanation = result["grounding_explanation"]
    assert explanation["standard_only"] is True
    assert explanation["active_only"] is False


# ---------------------------------------------------------------------------
# Strict standard / classification flags on grounding results
# ---------------------------------------------------------------------------


class StubGroundAdapter:
    """Adapter double returning one grounded hit with a controllable raw flag."""

    def __init__(self, raw_flag: str | None, *, is_active: bool = True) -> None:
        self._raw_flag = raw_flag
        self._is_active = is_active
        self.embedding_resolver_active = False

    def embedding_resolver(self) -> VocabularyEmbeddingResolver:
        return VocabularyEmbeddingResolver()

    def canonicalize_domain(self, domain: str | None) -> str | None:
        return domain

    def run_ground_tier(self, _tier, _query, *, constraints, limit) -> list[dict]:
        return [
            {
                "concept_id": 42,
                "concept_name": "Demo concept",
                "match_kind": "EXACT",
                "matched_label": "demo",
                "total_score": 1.0,
                "relevance": 1.0,
                "parsimony_penalty": 0.0,
                "broadness_bonus": 0.0,
                "embedding_score": None,
                "separation": 0,
                "standardized_from": None,
            }
        ]

    def concept_views(self, concept_ids) -> dict[int, dict]:
        return {
            42: {
                "concept_id": 42,
                "concept_name": "Demo concept",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "concept_class_id": "Clinical Finding",
                # omop-graph >= 2.1 projects omop-alchemy's two atomic
                # predicates, so the view carries strict, disjoint flags:
                # 'S' -> standard, 'C' -> classification, anything else neither.
                "standard_concept": self._raw_flag == "S",
                "classification_concept": self._raw_flag == "C",
                "is_active": self._is_active,
            }
        }


@pytest.mark.parametrize(
    ("raw_flag", "standard", "classification"),
    [
        ("S", True, False),
        ("C", False, True),
        (None, False, False),
    ],
)
def test_grounding_results_report_strict_flags(
    raw_flag: str | None, standard: bool, classification: bool
) -> None:
    adapter = StubGroundAdapter(raw_flag)
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain=None, vocabulary_id=None)

    hit = result["results"][0]
    assert hit["standard_concept"] is standard
    assert hit["classification_concept"] is classification


def test_classification_result_is_returned_not_dropped() -> None:
    # Labelling, not filtering: a classification concept is a real grounding answer
    # and callers decide whether it is an acceptable mapping target.
    adapter = StubGroundAdapter("C")
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain=None, vocabulary_id=None)

    assert [hit["concept_id"] for hit in result["results"]] == [42]


def test_grounding_result_carries_the_graph_activity_field() -> None:
    adapter = StubGroundAdapter("S", is_active=False)
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain=None, vocabulary_id=None)

    assert result["results"][0]["is_active"] is False


def test_concept_views_are_requested_only_for_returned_concepts() -> None:
    """Metadata is fetched for the returned hits, not for every candidate."""

    class Recording(StubGroundAdapter):
        def __init__(self) -> None:
            super().__init__("S")
            self.requested: list[tuple[int, ...]] = []

        def concept_views(self, concept_ids):
            self.requested.append(tuple(concept_ids))
            return super().concept_views(concept_ids)

    adapter = Recording()
    ConceptGroundingService(GraphService(adapter)).ground(
        "demo", limit=5, domain=None, vocabulary_id=None
    )

    assert adapter.requested == [(42,)]


# ---------------------------------------------------------------------------
# Embedding tier availability and fallback
# ---------------------------------------------------------------------------


def test_embedding_tier_requires_a_query_encoder(monkeypatch) -> None:
    """A store plus a model is not enough to run the embedding tier.

    The read-oriented graph is built with ``write=False``, and omop-graph only
    encodes queries on demand through a write-capable interface. Without a
    Groundworkers-supplied encoder the resolver would run and silently match
    nothing, so the tier must report itself unavailable instead.
    """
    engine = create_engine("sqlite:///:memory:")
    configured = {
        "embedding_backend_factory": lambda: object(),
        "resolved_embedding_model": object(),
    }

    without_encoder = OmopGraphAdapter(engine, **configured)  # type: ignore[arg-type]
    with_encoder = OmopGraphAdapter(
        engine, **configured, model_backend_factory=lambda: object()  # type: ignore[arg-type]
    )

    # Simulate a graph that accepted the store/model configuration, so the encoder is
    # the only remaining difference between the two adapters.
    without_encoder._embedding_configured = True
    with_encoder._embedding_configured = True
    monkeypatch.setattr(without_encoder, "_get_kg", object)
    monkeypatch.setattr(with_encoder, "_get_kg", object)

    assert without_encoder.embedding_resolver_active is False
    assert with_encoder.embedding_resolver_active is True


def _fresh_configured_grounding_service(monkeypatch, *, configuration_error=None):
    adapter = OmopGraphAdapter(
        create_engine("sqlite:///:memory:"),
        embedding_backend_factory=lambda: object(),  # type: ignore[arg-type]
        resolved_embedding_model=object(),  # type: ignore[arg-type]
        model_backend_factory=lambda: object(),  # type: ignore[arg-type]
    )
    setup_calls = 0
    tiers: list[tuple[str, ...]] = []

    def initialize_graph():
        nonlocal setup_calls
        setup_calls += 1
        adapter._embedding_configured = configuration_error is None
        adapter._embedding_configuration_error = configuration_error
        return object()

    def run_ground_tier(tier, _query, *, constraints, limit):
        tiers.append(tuple(type(resolver).__name__ for resolver in tier))
        return []

    async def async_run_ground_tier(tier, _query, *, constraints, limit):
        tiers.append(tuple(type(resolver).__name__ for resolver in tier))
        return []

    monkeypatch.setattr(adapter, "_get_kg", initialize_graph)
    monkeypatch.setattr(adapter, "run_ground_tier", run_ground_tier)
    monkeypatch.setattr(adapter, "async_run_ground_tier", async_run_ground_tier)
    monkeypatch.setattr(adapter, "concept_views", lambda _concept_ids: {})
    return ConceptGroundingService(GraphService(adapter)), tiers, lambda: setup_calls


def test_first_grounding_call_plans_embedding_after_cold_graph_setup(monkeypatch) -> None:
    service, tiers, setup_calls = _fresh_configured_grounding_service(monkeypatch)

    service.ground("rare condition", limit=5, domain=None, vocabulary_id=None)

    assert setup_calls() == 1
    assert ("VocabularyEmbeddingResolver",) in tiers


def test_first_async_grounding_call_plans_embedding_after_cold_graph_setup(
    monkeypatch,
) -> None:
    service, tiers, setup_calls = _fresh_configured_grounding_service(monkeypatch)

    import asyncio

    asyncio.run(
        service.async_ground("rare condition", limit=5, domain=None, vocabulary_id=None)
    )

    assert setup_calls() == 1
    assert ("VocabularyEmbeddingResolver",) in tiers


def test_embedding_configuration_failure_is_reported_with_lexical_fallback(
    monkeypatch,
) -> None:
    detail = "Embedding configuration failed with RuntimeError; lexical grounding remains available."
    service, tiers, _ = _fresh_configured_grounding_service(
        monkeypatch, configuration_error=detail
    )

    result = service.ground("rare condition", limit=5, domain=None, vocabulary_id=None)

    assert all("VocabularyEmbeddingResolver" not in tier for tier in tiers)
    assert result["grounding_explanation"]["embedding_tier_detail"] == detail


def test_embedding_configuration_failure_is_not_reported_when_embedding_disabled(
    monkeypatch,
) -> None:
    service, _, _ = _fresh_configured_grounding_service(
        monkeypatch,
        configuration_error="Embedding configuration failed with RuntimeError; "
        "lexical grounding remains available.",
    )
    # Set up the graph first, so the configuration error is already recorded and
    # only include_embedding=False can be what keeps it out of the explanation.
    assert service._graph.embedding_resolver_active is False

    result = service.ground(
        "rare condition",
        limit=5,
        domain=None,
        vocabulary_id=None,
        include_embedding=False,
    )

    assert result["grounding_explanation"]["embedding_tier_detail"] is None


def test_encode_query_without_a_model_backend_reports_tier_unavailable() -> None:
    adapter = OmopGraphAdapter(create_engine("sqlite:///:memory:"))

    with pytest.raises(EmbeddingTierUnavailable) as excinfo:
        adapter._encode_query("diabetes")

    assert "embedding_model_name" in excinfo.value.message


def test_encode_query_failure_detail_hides_provider_errors(monkeypatch) -> None:
    def exploding_backend():
        raise RuntimeError("ollama at http://localhost:11434 rejected api_key=sk-abc123")

    adapter = OmopGraphAdapter(
        create_engine("sqlite:///:memory:"),
        model_backend_factory=exploding_backend,  # type: ignore[arg-type]
    )

    with pytest.raises(EmbeddingTierUnavailable) as excinfo:
        adapter._encode_query("diabetes")

    detail = excinfo.value.message
    assert "sk-abc123" not in detail
    assert "localhost:11434" not in detail
    assert "RuntimeError" in detail
    assert "lexical tiers remain available" in detail


class TierSkippingAdapter(StubGroundAdapter):
    """Fails the embedding tier and succeeds on a later lexical tier."""

    def __init__(self) -> None:
        super().__init__("S")
        self.embedding_resolver_active = True
        self.tiers_attempted: list[str] = []

    def run_ground_tier(self, tier, query, *, constraints, limit):
        names = "+".join(type(resolver).__name__ for resolver in tier)
        self.tiers_attempted.append(names)
        if "VocabularyEmbeddingResolver" in names:
            raise EmbeddingTierUnavailable("encoder offline; lexical tiers remain available")
        if "PartialLabelResolver" in names:
            return super().run_ground_tier(tier, query, constraints=constraints, limit=limit)
        return []


class GhostStoreAdapter(TierSkippingAdapter):
    """Runs the embedding tier through the real resolver over a store whose
    every vector belongs to a concept the CDM lacks."""

    def __init__(self) -> None:
        super().__init__()
        self.graph = GhostGraph(ghosts(25), set())

    def run_ground_tier(self, tier, query, *, constraints, limit):
        if not isinstance(tier[0], VocabularyEmbeddingResolver):
            return super().run_ground_tier(tier, query, constraints=constraints, limit=limit)
        self.tiers_attempted.append(type(tier[0]).__name__)
        matches = tier[0].get_matches(self.graph, query, query_embedding=QUERY_EMBEDDING)
        return [{"concept_id": m.matched_concept_id} for m in matches]


@pytest.mark.parametrize("adapter_type", [TierSkippingAdapter, GhostStoreAdapter])
def test_unavailable_or_empty_embedding_tier_falls_through_to_lexical_tiers(
    adapter_type,
) -> None:
    adapter = adapter_type()
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain="Condition", vocabulary_id=None)

    # The embedding tier was attempted, gave nothing, and the partial tier answered.
    assert any("VocabularyEmbeddingResolver" in name for name in adapter.tiers_attempted)
    assert [hit["concept_id"] for hit in result["results"]] == [42]
    assert result["grounding_explanation"]["matched_tier"] == "EXACT"


def test_skipped_embedding_tier_is_reported_not_silent() -> None:
    adapter = TierSkippingAdapter()
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain="Condition", vocabulary_id=None)

    detail = result["grounding_explanation"]["embedding_tier_detail"]
    assert detail is not None
    assert "lexical tiers remain available" in detail


def test_healthy_grounding_reports_no_embedding_tier_detail() -> None:
    adapter = StubGroundAdapter("S")
    service = ConceptGroundingService(GraphService(adapter))

    result = service.ground("demo", limit=5, domain=None, vocabulary_id=None)

    assert result["grounding_explanation"]["embedding_tier_detail"] is None


# ---------------------------------------------------------------------------
# Flag normalisation contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("value", "expected"),
    [("S", "S"), ("C", "C"), (None, None), ("", None), ("   ", None), (" S ", "S")],
)
def test_raw_flag_normalization(value: str | None, expected: str | None) -> None:
    """Groundworkers delegates flag normalisation rather than reimplementing it.

    The private ``_normalise_raw_flag`` duplicate is gone; ``normalised_flag`` is
    omop-alchemy's published Python counterpart to ``normalised_flag_expr``, so
    the Python and SQL halves cannot drift.
    """
    assert normalised_flag(value) == expected


def test_invalid_reason_normalization_matches_the_activity_contract() -> None:
    # Validity uses the same normalization: 'D'/'U' are inactive; NULL, blank and
    # whitespace-only are active.
    normalise = normalised_flag

    assert normalise("D") == "D"
    assert normalise("U") == "U"
    assert normalise(None) is None
    assert normalise("") is None
    assert normalise("  ") is None
