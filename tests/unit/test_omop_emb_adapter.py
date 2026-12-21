from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omop_emb import EmbeddingRole, MetricType
from sqlalchemy.orm import Session

from groundworkers.adapters.omop_emb import CandidateSearchLimits, OmopEmbAdapter
from groundworkers.base.errors import GroundworkersError


def model_record(
    *,
    model_name: str = "demo-model",
    provider_type: str = "ollama",
) -> SimpleNamespace:
    return SimpleNamespace(
        model_name=model_name,
        provider_type=provider_type,
        metric_type=MetricType.COSINE,
        index_config=None,
    )


class StubModelBackend:
    def __init__(
        self,
        *,
        model: str = "demo-model",
        provider: str = "ollama",
        vectors: object = ((0.1, 0.2, 0.3),),
    ) -> None:
        self.model = model
        self.provider = provider
        self.vectors = vectors
        self.calls: list[dict[str, object]] = []

    def embed_texts(self, texts, *, role, batch_size=None):
        self.calls.append({"texts": texts, "role": role, "batch_size": batch_size})
        return self.vectors

    async def async_embed_texts(self, texts, *, role, batch_size=None):
        self.calls.append(
            {
                "texts": texts,
                "role": role,
                "batch_size": batch_size,
                "async": True,
            }
        )
        return self.vectors


class StubReader:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_nearest_concepts_from_query_texts(
        self,
        query_texts,
        model_backend,
        *,
        concept_filter=None,
        batch_size=None,
        k=None,
        faiss_index_config=None,
    ):
        model_backend.embed_texts(
            list(query_texts), role=EmbeddingRole.QUERY, batch_size=batch_size
        )
        self.calls.append(
            {
                "query_texts": query_texts,
                "model_backend": model_backend,
                "concept_filter": concept_filter,
                "batch_size": batch_size,
                "k": k,
                "faiss_index_config": faiss_index_config,
            }
        )
        return ((nearest_match(),),)

    def get_embeddings_by_concept_ids(self, concept_ids):
        self.calls.append({"concept_ids": concept_ids})
        return {111: np.array([0.1, 0.2, 0.3])}

    def get_nearest_concepts(self, query_embedding, **kwargs):
        self.calls.append({"query_embedding": query_embedding, **kwargs})
        return ((nearest_match(concept_id=111), nearest_match(concept_id=222)),)


def nearest_match(*, concept_id: int = 111) -> SimpleNamespace:
    """Mirrors omop_emb.NearestConceptMatch, including the domain/vocabulary
    fields added in omop-emb 2.1 that the adapter previously discarded."""
    return SimpleNamespace(
        concept_id=concept_id,
        concept_name="Hypertension" if concept_id == 111 else "Essential hypertension",
        domain_id="Condition",
        vocabulary_id="SNOMED",
        similarity=0.9876543,
        is_standard=True,
        is_classification=False,
        is_active=True,
    )


def build_adapter(
    *,
    model_backend: StubModelBackend | None = None,
    cdm_session_factory: Callable[[], Session] | None = None,
) -> OmopEmbAdapter:
    return OmopEmbAdapter(
        backend_factory=lambda: object(),  # type: ignore[arg-type,return-value]
        backend_type="pgvector",
        default_model_name="demo-model",
        model_backend_factory=(lambda: model_backend) if model_backend else None,  # type: ignore[arg-type,return-value]
        cdm_session_factory=cdm_session_factory,
    )


def test_search_requires_model_backend_but_stored_neighbours_do_not(monkeypatch):
    adapter = build_adapter()
    record = model_record()
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)

    with pytest.raises(GroundworkersError) as caught:
        adapter.search("hypertension", 5, None, None, False, True, None)

    assert caught.value.code == "BACKEND_UNAVAIL"
    assert "configured embedding model" in caught.value.message

    result = adapter.get_neighbours(111, 5, None)
    assert result["query_concept_id"] == 111
    assert [match["concept_id"] for match in result["results"]] == [222]


def test_search_uses_configured_model_backend_and_serialises_matches(monkeypatch):
    backend = StubModelBackend()
    adapter = build_adapter(model_backend=backend)
    record = model_record()
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    monkeypatch.setattr(adapter, "_build_concept_filter", lambda **kwargs: kwargs)

    def nearest(**kwargs):
        reader.calls.append(kwargs)
        return ((nearest_match(),),)

    monkeypatch.setattr(reader, "get_nearest_concepts", nearest)

    result = adapter.search(
        query="hypertension",
        limit=7,
        domain="Condition",
        vocabulary="SNOMED",
        standard_only=True,
        active_only=True,
        model_name=None,
    )

    assert result == {
        "query_text": "hypertension",
        "model_name": "demo-model",
        "results": [
            {
                "concept_id": 111,
                "concept_name": "Hypertension",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "similarity": 0.987654,
                # One wire vocabulary across every tool: standard_concept, not
                # is_standard. classification_concept is None because the
                # embedding sidecar stores no 'C' column, so this channel cannot
                # distinguish a classification concept from an unflagged one.
                "standard_concept": True,
                "classification_concept": False,
                "is_active": True,
            }
        ],
    }
    (call,) = reader.calls
    np.testing.assert_allclose(call["query_embedding"], [[0.1, 0.2, 0.3]], rtol=1e-6)
    assert {key: value for key, value in call.items() if key != "query_embedding"} == {
        "concept_filter": {
            "domain": "Condition",
            "vocabulary": "SNOMED",
            "standard_only": True,
            "active_only": True,
        },
        "k": 7,
        "faiss_index_config": None,
        "cdm_concepts_only": False,
    }
    assert backend.calls == [
        {
            "texts": ["hypertension"],
            "role": EmbeddingRole.QUERY,
            "batch_size": None,
        }
    ]


def test_encode_uses_query_role_and_returns_vector_payload(monkeypatch):
    backend = StubModelBackend()
    adapter = build_adapter(model_backend=backend)
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())

    result = adapter.encode(text="diabetes mellitus", model_name=None)

    assert result == {
        "text": "diabetes mellitus",
        "model_name": "demo-model",
        "dimensions": 3,
        "vector": pytest.approx([0.1, 0.2, 0.3]),
    }
    assert backend.calls == [
        {
            "texts": ["diabetes mellitus"],
            "role": EmbeddingRole.QUERY,
            "batch_size": None,
        }
    ]


def test_encode_rejects_invalid_embedding_shape(monkeypatch):
    backend = StubModelBackend(vectors=(0.1, 0.2, 0.3))
    adapter = build_adapter(model_backend=backend)
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())

    with pytest.raises(GroundworkersError) as caught:
        adapter.encode("hypertension", None)

    assert caught.value.code == "QUERY_ERROR"


def test_async_encode_repeated_calls_use_native_async_backend(monkeypatch):
    backend = StubModelBackend()
    adapter = build_adapter(model_backend=backend)
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())

    async def invoke_twice() -> tuple[dict, dict]:
        return (
            await adapter.async_encode("first", None),
            await adapter.async_encode("second", None),
        )

    first, second = asyncio.run(invoke_twice())

    assert first["vector"] == [0.1, 0.2, 0.3]
    assert second["vector"] == [0.1, 0.2, 0.3]
    assert [call["texts"] for call in backend.calls] == [["first"], ["second"]]
    assert all(call["async"] is True for call in backend.calls)


def test_async_search_embeds_natively_before_stored_vector_lookup(monkeypatch):
    backend = StubModelBackend()
    adapter = build_adapter(model_backend=backend)
    record = model_record()
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    monkeypatch.setattr(adapter, "_build_concept_filter", lambda **kwargs: kwargs)

    result = asyncio.run(
        adapter.async_search(
            "hypertension", 7, "Condition", "SNOMED", True, True, None
        )
    )

    assert result["results"][0]["concept_id"] == 111
    assert backend.calls == [
        {
            "texts": ["hypertension"],
            "role": EmbeddingRole.QUERY,
            "batch_size": None,
            "async": True,
        }
    ]
    assert reader.calls[0]["k"] == 7


def test_async_search_batch_embeds_and_searches_aligned_queries(monkeypatch):
    backend = StubModelBackend(vectors=((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)))
    adapter = build_adapter(model_backend=backend)
    record = model_record()
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    monkeypatch.setattr(adapter, "_build_concept_filter", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        reader,
        "get_nearest_concepts",
        lambda **kwargs: ((nearest_match(concept_id=111),), (nearest_match(concept_id=222),)),
    )

    result = asyncio.run(
        adapter.async_search_batch(
            ["hypertension", "diabetes"],
            7,
            "Condition",
            "SNOMED",
            True,
            True,
            None,
            batch_size=16,
        )
    )

    assert [len(row) for row in result["results"]] == [1, 1]
    assert [row[0]["concept_id"] for row in result["results"]] == [111, 222]
    assert backend.calls == [
        {
            "texts": ["hypertension", "diabetes"],
            "role": EmbeddingRole.QUERY,
            "batch_size": 16,
            "async": True,
        }
    ]


def test_async_search_batch_rejects_misaligned_results(monkeypatch):
    backend = StubModelBackend(vectors=((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)))
    adapter = build_adapter(model_backend=backend)
    record = model_record()
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: record)
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    monkeypatch.setattr(adapter, "_build_concept_filter", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        reader,
        "get_nearest_concepts",
        lambda **kwargs: ((nearest_match(concept_id=111),),),
    )

    with pytest.raises(GroundworkersError) as caught:
        asyncio.run(
            adapter.async_search_batch(
                ["hypertension", "diabetes"],
                7,
                "Condition",
                "SNOMED",
                True,
                True,
                None,
            )
        )

    assert caught.value.code == "BACKEND_UNAVAIL"


@pytest.mark.parametrize("mode", ["sync", "async", "batch"])
def test_candidate_search_backfills_empty_valid_hits_and_reuses_vector(
    monkeypatch, mode
):
    vectors = (
        ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)) if mode == "batch" else ((0.1, 0.2, 0.3),)
    )
    backend = StubModelBackend(vectors=vectors)
    adapter = build_adapter(model_backend=backend)
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)

    def search(**kwargs):
        reader.calls.append(kwargs)
        if kwargs["concept_filter"].require_standard:
            rows = ((nearest_match(),), (nearest_match(concept_id=222),))
            return rows[: len(vectors)]
        if mode == "batch":
            return ((), (nearest_match(concept_id=333), nearest_match(concept_id=222)))
        return ()

    monkeypatch.setattr(reader, "get_nearest_concepts", search)
    filters = (
        CandidateSearchLimits(valid=25, standard=5),
        "Condition",
        "SNOMED",
        True,
        True,
        None,
    )
    if mode == "sync":
        result = adapter.search("hypertension", *filters)
    elif mode == "async":
        result = asyncio.run(adapter.async_search("hypertension", *filters))
    else:
        result = asyncio.run(
            adapter.async_search_batch(["hypertension", "diabetes"], *filters)
        )

    groups = result["results"] if mode == "batch" else [result["results"]]
    expected = [[111], [333, 222]] if mode == "batch" else [[111]]
    assert [[row["concept_id"] for row in hits] for hits in groups] == expected
    valid, backfill = reader.calls
    assert [valid["k"], backfill["k"]] == [25, 5]
    assert valid["concept_filter"].require_standard is False
    assert backfill["concept_filter"].require_standard is True
    for call in reader.calls:
        assert call["concept_filter"].domains == ("Condition",)
        assert call["concept_filter"].vocabularies == ("SNOMED",)
        assert call["concept_filter"].require_active is True
    assert valid["query_embedding"] is backfill["query_embedding"]
    assert len(backend.calls) == 1


@pytest.mark.parametrize("mixed_batch", [False, True])
def test_candidate_search_backfills_only_queries_with_fewer_distinct_standard_hits(
    monkeypatch, mixed_batch
):
    vectors = [(0.1, 0.2, 0.3)]
    queries = ["hypertension"]
    enough = (nearest_match(), nearest_match(concept_id=222))
    enough[0].domain_id = "condition"
    different_domain = nearest_match(concept_id=444)
    different_domain.domain_id = "Observation"
    nonstandard = nearest_match(concept_id=555)
    nonstandard.is_standard = False
    few = nearest_match(concept_id=333)

    candidates = (enough,)
    if mixed_batch:
        vectors.append((0.4, 0.5, 0.6))
        queries.append("diabetes")
        candidates += ((few, few, different_domain, nonstandard),)

    backend = StubModelBackend(vectors=vectors)
    adapter = build_adapter(model_backend=backend)
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)

    def search(**kwargs):
        reader.calls.append(kwargs)
        if kwargs["concept_filter"].require_standard:
            return ((few, nearest_match(concept_id=666)),)
        return candidates

    monkeypatch.setattr(reader, "get_nearest_concepts", search)
    result = asyncio.run(
        adapter.async_search_batch(
            queries,
            CandidateSearchLimits(valid=25, standard=2),
            "Condition",
            None,
            True,
            True,
            None,
        )
    )

    result_ids = [[row["concept_id"] for row in hits] for hits in result["results"]]
    assert result_ids[0] == [111, 222]
    assert [call["k"] for call in reader.calls] == ([25, 2] if mixed_batch else [25])
    if mixed_batch:
        assert result_ids[1] == [333, 444, 555, 666]
        np.testing.assert_array_equal(reader.calls[1]["query_embedding"], [vectors[1]])
    assert len(backend.calls) == 1


def test_candidate_search_rejects_misaligned_standard_backfill(monkeypatch):
    vectors = [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)]
    adapter = build_adapter(model_backend=StubModelBackend(vectors=vectors))
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)

    def search(**kwargs):
        if kwargs["concept_filter"].require_standard:
            return ((nearest_match(),),)
        return ((), ())

    monkeypatch.setattr(reader, "get_nearest_concepts", search)

    with pytest.raises(GroundworkersError, match="misaligned batch results") as caught:
        asyncio.run(
            adapter.async_search_batch(
                ["hypertension", "diabetes"],
                CandidateSearchLimits(valid=25, standard=2),
                "Condition",
                None,
                True,
                True,
                None,
            )
        )

    assert caught.value.code == "BACKEND_UNAVAIL"


def test_live_encoding_rejects_registered_model_that_is_not_configured(monkeypatch):
    backend = StubModelBackend(model="configured-model")
    adapter = build_adapter(model_backend=backend)
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())

    with pytest.raises(GroundworkersError) as caught:
        adapter.encode("hypertension", None)

    assert caught.value.code == "INVALID_INPUT"
    assert backend.calls == []


def test_model_backend_failure_does_not_expose_provider_error(monkeypatch):
    def fail():
        raise RuntimeError("secret-token")

    adapter = OmopEmbAdapter(
        backend_factory=lambda: object(),  # type: ignore[arg-type,return-value]
        backend_type="pgvector",
        default_model_name="demo-model",
        model_backend_factory=fail,
    )
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())

    with pytest.raises(GroundworkersError) as caught:
        adapter.encode("hypertension", None)

    assert caught.value.code == "BACKEND_UNAVAIL"
    assert "secret-token" not in caught.value.message


def test_reader_uses_registry_provider_metric_and_faiss_cache(monkeypatch):
    captured: dict[str, object] = {}

    class CapturingReader:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    adapter = OmopEmbAdapter(
        backend_factory=lambda: "store",  # type: ignore[arg-type,return-value]
        backend_type="pgvector",
        faiss_cache_dir="faiss-cache",
    )
    monkeypatch.setattr(
        "groundworkers.adapters.omop_emb.EmbeddingReaderInterface", CapturingReader
    )

    adapter._build_reader(model_record(provider_type="openai"))

    assert captured == {
        "model": "demo-model",
        "backend": "store",
        "metric_type": MetricType.COSINE,
        "cdm_session_factory": None,
        "provider_type": "openai",
        "faiss_cache_dir": "faiss-cache",
    }


def test_reader_is_cached_until_adapter_close(monkeypatch):
    created: list[object] = []

    class CapturingReader:
        def __init__(self, **kwargs):
            created.append(self)

    adapter = OmopEmbAdapter(
        backend_factory=lambda: "store",  # type: ignore[arg-type,return-value]
        backend_type="pgvector",
    )
    monkeypatch.setattr(
        "groundworkers.adapters.omop_emb.EmbeddingReaderInterface", CapturingReader
    )
    record = model_record()

    first = adapter._build_reader(record)
    second = adapter._build_reader(record)

    assert first is second
    assert len(created) == 1

    adapter.close()
    third = adapter._build_reader(record)

    assert third is not first
    assert len(created) == 2


def test_legacy_registry_is_reported_as_a_specific_tool_error() -> None:
    from omop_emb.utils.errors import LegacyRegistryError

    def fail():
        raise LegacyRegistryError("legacy registry")

    adapter = OmopEmbAdapter(
        backend_factory=fail,
        backend_type="pgvector",
    )
    status = adapter.index_status()

    assert status["available"] is False
    assert "predates omop-emb 3.0" in status["detail"]
    with pytest.raises(GroundworkersError) as caught:
        adapter._get_backend()
    assert caught.value.code == "LEGACY_REGISTRY"


def test_resolve_model_name_uses_registry_record(monkeypatch):
    adapter = build_adapter()
    monkeypatch.setattr(
        adapter,
        "_resolve_model_record",
        lambda _: model_record(model_name="resolved-model"),
    )

    assert adapter.resolve_model_name() == "resolved-model"


@pytest.mark.parametrize("with_cdm", [True, False])
def test_every_search_returns_only_cdm_concepts_when_a_cdm_is_configured(
    monkeypatch, with_cdm
):
    adapter = build_adapter(
        model_backend=StubModelBackend(),
        cdm_session_factory=Mock() if with_cdm else None,
    )
    reader = StubReader()
    monkeypatch.setattr(adapter, "_resolve_model_record", lambda _: model_record())
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)

    adapter.search("query", 2, None, None, False, True, None)
    asyncio.run(adapter.async_search("query", 2, None, None, False, True, None))
    asyncio.run(adapter.async_search_batch(["query"], 2, None, None, False, True))
    adapter.get_neighbours(111, 1)

    searches = [call for call in reader.calls if "k" in call]
    assert len(searches) == 4
    assert all(call["cdm_concepts_only"] is with_cdm for call in searches)
