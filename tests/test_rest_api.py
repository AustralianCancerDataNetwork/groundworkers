from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from omop_emb import EmbeddingRole

from groundworkers.adapters.omop_emb import OmopEmbAdapter
from groundworkers.app import Adapters, GroundworkersApp, Services
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.workers import TOOL_WORKER_LIMIT, run_blocking
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.services.mapping import MappingService
from groundworkers.services.source_planning.assisted import AssistedColumnRoleClassifier
from groundworkers.services.source_planning.models import (
    IngestionPlan,
    PreIngestBundle,
    SourceFormat,
)
from groundworkers.services.source_planning.service import SourcePlanningService
from groundworkers.services.source_planning.warnings import PlanningWarning
from groundworkers.services.vocab import VocabService
from groundworkers.transports.rest import create_rest_app
from groundworkers.transports.rest.api import _status_code_for_error
from tests.support.stack_config import build_cdm_stack


class FakeMappingService:
    def __init__(self, response: dict | None = None) -> None:
        payload = response or {
            "query": "type 2 diabetes",
            "status": "no_match",
            "constraints": {
                "domain_id": "Condition",
                "vocabulary_id": None,
                "standard_only": False,
                "active_only": True,
                "parent_ids": None,
            },
            "channels": {
                "exact": {
                    "available": True,
                    "results": [],
                    "retrieval_notes": ["case-insensitive exact match"],
                }
            },
            "standardized_candidates": [],
            "candidate_union": [],
            "warnings": [],
        }

        self.async_concept_candidate_bundle = AsyncMock(return_value=payload)


class FakeSourcePlanningService:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def async_plan_source_assisted(
        self,
        content: bytes,
        *,
        filename: str | None = None,
        caller_hint: str | None = None,
    ):
        self.calls.append(
            {
                "content": content,
                "filename": filename,
                "caller_hint": caller_hint,
            }
        )
        return PreIngestBundle(
            plan=IngestionPlan(
                format_detected=SourceFormat.CSV,
                caller_hint=caller_hint,
                hint_matches=True,
            ),
            warnings=[PlanningWarning(code="TEST_WARNING", message="demo warning")],
            errors=[],
            elapsed_ms=12,
            llm_tier_used=True,
            detected_source_system="redcap",
        )


def _client(
    *,
    mapping=None,
    source_planning=None,
    base_path: str = "/v1",
    raise_server_exceptions: bool = True,
) -> TestClient:
    config = build_app_config_from_stack(build_cdm_stack())
    app = GroundworkersApp(
        config=config,
        adapters=Adapters(),
        services=Services(
            mapping=mapping,
            source_planning=source_planning,
        ),
    )
    return TestClient(
        create_rest_app(app, base_path=base_path),
        raise_server_exceptions=raise_server_exceptions,
    )


def test_candidate_bundle_endpoint_calls_mapping_service() -> None:
    mapping = FakeMappingService()
    client = _client(mapping=mapping, source_planning=FakeSourcePlanningService())

    response = client.post(
        "/v1/mapping/candidate-bundle",
        json={
            "query": "type 2 diabetes",
            "domain_id": "Condition",
            "include_embedding": False,
            "per_channel_limit": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["query"] == "type 2 diabetes"
    assert response.json()["status"] == "no_match"
    assert "warnings" not in response.json()
    mapping.async_concept_candidate_bundle.assert_awaited_once_with(
        "type 2 diabetes",
        domain="Condition",
        vocabulary_id=None,
        standard_only=False,
        active_only=True,
        include_synonyms=True,
        include_normalized=True,
        include_fulltext=True,
        include_embedding=False,
        include_standard_mappings=True,
        include_hierarchy_context=False,
        include_relationship_summary=False,
        parent_ids=None,
        per_channel_limit=5,
        overall_limit=30,
        model_name=None,
    )


def test_candidate_bundle_endpoint_serializes_scoped_normalized_channel() -> None:
    vocab = Mock(spec=VocabService)
    vocab.search_exact.return_value = []
    vocab.search_normalized_with_plan.return_value = ([], "scoped_scan")
    client = _client(mapping=MappingService(vocab))

    response = client.post(
        "/v1/mapping/candidate-bundle",
        json={
            "query": "type 2 diabetes",
            "parent_ids": [201820],
            "include_embedding": False,
            "include_fulltext": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["channels"]["normalized"]["plan"] == "scoped_scan"
    assert vocab.search_normalized_with_plan.call_args.kwargs["parent_ids"] == [201820]


def test_assisted_plan_endpoint_decodes_and_serializes_bundle() -> None:
    source_planning = FakeSourcePlanningService()
    client = _client(mapping=FakeMappingService(), source_planning=source_planning)

    response = client.post(
        "/v1/source-planning/assisted-plan",
        json={
            "content": "a,b\n1,2\n",
            "filename": "demo.csv",
            "caller_hint": "data_dictionary",
            "include_intermediate": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["plan"]["format_detected"] == "CSV"
    assert payload["detected_source_system"] == "redcap"
    assert payload["structural_skip_field_types"] == []
    assert payload["packed_value_column_hint"] is None
    assert payload["llm_tier_used"] is True
    assert source_planning.calls == [
        {
            "content": b"a,b\n1,2\n",
            "filename": "demo.csv",
            "caller_hint": "data_dictionary",
        }
    ]


def test_assisted_plan_endpoint_runs_real_service_and_classifier() -> None:
    complete = AsyncMock(
        return_value={
            "decisions": [
                {"header": "unknown_a", "role": "values", "confidence": 0.93}
            ],
        }
    )
    service = SourcePlanningService(
        assisted_classifier=AssistedColumnRoleClassifier(
            Mock(async_complete_structured=complete)
        )
    )
    client = _client(mapping=FakeMappingService(), source_planning=service)

    response = client.post(
        "/v1/source-planning/assisted-plan",
        json={
            "content": "unknown_a,unknown_b\nA,B\n",
            "filename": "diagnoses.csv",
            "include_intermediate": True,
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["llm_tier_used"] is True
    annotation = result["annotated_tables"][0]["column_annotations"]["unknown_a"]
    assert annotation["role"] == "values"
    assert annotation["detection_tier"] == "LLM"
    complete.assert_awaited_once()


def test_sequential_rest_calls_use_one_loop_for_the_shared_embedding_model(monkeypatch):
    class LoopBoundEncoder:
        model = "test-model"
        provider = "ollama"

        def __init__(self):
            self.loop = None
            self.queries = []

        async def async_embed_texts(self, texts, *, role):
            assert role == EmbeddingRole.QUERY
            loop = asyncio.get_running_loop()
            if self.loop is not None and self.loop is not loop:
                raise RuntimeError("Embedding model used from a second event loop")
            self.loop = loop
            self.queries.extend(texts)
            return [[0.1, 0.2]]

        def embed_texts(self, texts, *, role):
            return asyncio.run(self.async_embed_texts(texts, role=role))

    encoder = LoopBoundEncoder()
    reader = Mock()
    reader.get_nearest_concepts.return_value = ((),)

    def search_from_text(*, query_texts, model_backend, **kwargs):
        model_backend.embed_texts(query_texts, role=EmbeddingRole.QUERY)
        return ((),)

    reader.get_nearest_concepts_from_query_texts.side_effect = search_from_text
    adapter = OmopEmbAdapter(
        backend_factory=Mock(),
        backend_type="pgvector",
        model_backend_factory=lambda: encoder,
    )
    record = SimpleNamespace(
        model_name=encoder.model, provider_type=encoder.provider, index_config=None
    )
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    vocab = Mock()
    vocab.search_exact.return_value = []
    mapping = MappingService(vocab, emb_adapter=adapter)

    with _client(mapping=mapping) as client:
        responses = [
            client.post(
                "/v1/mapping/candidate-bundle",
                json={
                    "query": term,
                    "include_normalized": False,
                    "include_fulltext": False,
                    "include_standard_mappings": False,
                    "per_channel_limit": 2,
                },
            )
            for term in ("first", "second")
        ]
    for response in responses:
        assert response.status_code == 200, response.text
    payloads = [response.json() for response in responses]
    channels = [payload["channels"]["embedding"] for payload in payloads]
    assert encoder.queries == ["first", "second"]
    for payload, channel in zip(payloads, channels, strict=True):
        assert channel == {
            "available": True,
            "results": [],
            "retrieval_notes": ["semantic retrieval from omop-emb"],
            "requested": 2,
            "returned": 0,
            "dropped_not_in_vocabulary": 0,
        }
        assert payload["warnings"] == [
            "Embedding channel returned 0 of 2 requested results."
        ]


def test_candidate_bundle_endpoint_returns_backend_unavailable_when_service_missing() -> (
    None
):
    client = _client(source_planning=FakeSourcePlanningService())

    response = client.post(
        "/v1/mapping/candidate-bundle", json={"query": "type 2 diabetes"}
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": True,
        "code": "BACKEND_UNAVAIL",
        "message": "mapping service is unavailable because the OMOP vocabulary backend is not configured",
        "retryable": True,
    }


@pytest.mark.parametrize(
    "limits",
    (
        {"per_channel_limit": 21},
        {"overall_limit": 101},
    ),
)
def test_candidate_bundle_rest_bounds_reject_unbounded_work(limits) -> None:
    client = _client(
        mapping=FakeMappingService(),
        source_planning=FakeSourcePlanningService(),
    )

    response = client.post(
        "/v1/mapping/candidate-bundle",
        json={"query": "diabetes", **limits},
    )

    assert response.status_code == 422


def test_unexpected_rest_error_returns_correlation_safe_internal_error() -> None:
    class FailingMappingService:
        async def async_concept_candidate_bundle(self, query: str, **kwargs):
            raise RuntimeError("postgresql://user:password@db/omop")

    client = _client(
        mapping=FailingMappingService(),
        source_planning=FakeSourcePlanningService(),
        raise_server_exceptions=False,
    )

    response = client.post(
        "/v1/mapping/candidate-bundle",
        json={"query": "diabetes"},
    )

    assert response.status_code == 500
    assert response.json()["code"] == "INTERNAL_ERROR"
    assert "password" not in response.text


def test_value_error_is_exposed_as_invalid_input() -> None:
    class RejectingMappingService:
        async def async_concept_candidate_bundle(self, query: str, **kwargs):
            raise ValueError("query must be a non-empty string")

    client = _client(
        mapping=RejectingMappingService(), source_planning=FakeSourcePlanningService()
    )

    response = client.post("/v1/mapping/candidate-bundle", json={"query": ""})

    assert response.status_code == 400
    assert response.json() == {
        "error": True,
        "code": "INVALID_INPUT",
        "message": "query must be a non-empty string",
        "retryable": False,
    }


def test_groundworkers_error_code_maps_to_http_status() -> None:
    class FailingSourcePlanningService:
        async def async_plan_source_assisted(
            self,
            content: bytes,
            *,
            filename: str | None = None,
            caller_hint: str | None = None,
        ):
            raise GroundworkersError(
                "FORMAT_UNRECOGNISED", "unrecognised source format"
            )

    client = _client(
        mapping=FakeMappingService(), source_planning=FailingSourcePlanningService()
    )

    response = client.post(
        "/v1/source-planning/assisted-plan",
        json={"content": "bogus", "filename": "demo.unknown"},
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": True,
        "code": "FORMAT_UNRECOGNISED",
        "message": "unrecognised source format",
        "retryable": False,
    }


@pytest.mark.parametrize(
    ("code", "status"),
    (
        ("LEGACY_REGISTRY", 503),
        ("MISPLACED_REGISTRY", 503),
        ("MISSING_STORAGE_TABLE", 503),
        ("MODEL_REGISTRATION_CONFLICT", 409),
        ("READ_ONLY_STORE", 409),
    ),
)
def test_embedding_store_error_codes_map_to_conflict_or_unavailable(code, status):
    assert _status_code_for_error(code) == status


class BlockingMappingService(FakeMappingService):
    """Runs a blocking section through ``run_blocking``, as the real service does."""

    def __init__(self, blocking_section) -> None:
        super().__init__()
        payload = self.async_concept_candidate_bundle.return_value

        async def bundle(*_args, **_kwargs):
            await run_blocking(blocking_section)
            return payload

        self.async_concept_candidate_bundle = bundle


def _post_bundles_concurrently(mapping, count: int) -> list[int]:
    config = build_app_config_from_stack(build_cdm_stack())
    rest_app = create_rest_app(
        GroundworkersApp(
            config=config,
            adapters=Adapters(),
            services=Services(mapping=mapping),
        )
    )

    async def post_all() -> list[int]:
        transport = httpx.ASGITransport(app=rest_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                *(
                    client.post(
                        "/v1/mapping/candidate-bundle",
                        json={"query": "type 2 diabetes"},
                    )
                    for _ in range(count)
                )
            )
        return [response.status_code for response in responses]

    return anyio.run(post_all)


def test_concurrent_rest_requests_run_blocking_work_off_the_event_loop() -> None:
    # Both blocking sections must be in flight at once to pass the barrier. If
    # they ran on the event loop, the first would hold the loop and the barrier
    # would break.
    barrier = threading.Barrier(2, timeout=5)
    loop_thread = threading.get_ident()
    worker_threads: list[int] = []

    def blocking_section() -> None:
        worker_threads.append(threading.get_ident())
        barrier.wait()

    statuses = _post_bundles_concurrently(BlockingMappingService(blocking_section), 2)

    assert statuses == [200, 200]
    assert loop_thread not in worker_threads


def test_concurrent_rest_requests_share_the_worker_thread_limit() -> None:
    lock = threading.Lock()
    running = 0
    peak = 0

    def blocking_section() -> None:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.2)
        with lock:
            running -= 1

    statuses = _post_bundles_concurrently(
        BlockingMappingService(blocking_section), TOOL_WORKER_LIMIT + 3
    )

    assert statuses == [200] * (TOOL_WORKER_LIMIT + 3)
    assert peak == TOOL_WORKER_LIMIT
