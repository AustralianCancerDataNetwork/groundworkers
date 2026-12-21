from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from oa_configurator import CDMDatabaseConfig, ConnectionConfig, Resolver
from omop_alchemy.config import create_cdm_engines
from omop_alchemy.cross_database import cdm_sessionmaker
from omop_emb import MetricType
from omop_graph.graph.kg import KnowledgeGraph
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.base.domain_names import DomainNameResolver
from tests.support.stack_config import build_cdm_stack


def test_async_query_encoding_uses_native_model_api_repeatedly():
    class AsyncOnlyBackend:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def embed_texts(self, *args, **kwargs):
            raise AssertionError("sync embedding API must not be called")

        async def async_embed_texts(self, texts, *, role):
            self.calls.extend(texts)
            return [[0.1, 0.2, 0.3] for _ in texts]

    backend = AsyncOnlyBackend()
    adapter = OmopGraphAdapter(
        _engine_with_graph_tables(),
        model_backend_factory=lambda: backend,  # type: ignore[arg-type,return-value]
    )

    async def invoke_twice():
        return (
            await adapter._async_encode_query("first"),
            await adapter._async_encode_query("second"),
        )

    first, second = asyncio.run(invoke_twice())

    assert first.shape == (1, 3)
    assert second.shape == (1, 3)
    assert backend.calls == ["first", "second"]


def test_embedding_resolver_requires_complete_configuration():
    engine = _engine_with_graph_tables()

    assert OmopGraphAdapter(engine).embedding_resolver_active is False
    assert (
        OmopGraphAdapter(
            engine,
            embedding_backend_factory=lambda: object(),  # type: ignore[arg-type,return-value]
        ).embedding_resolver_active
        is False
    )


def test_knowledge_graph_receives_complete_read_only_embedding_configuration(
    monkeypatch,
):
    captured: dict[str, object] = {}
    embedding_backend = object()
    resolved_model = SimpleNamespace(model="demo-model")

    class FakeEmbeddingConfiguration:
        def __init__(self, **kwargs):
            captured["embedding_configuration_object"] = self
            captured["embedding_configuration"] = kwargs

    class FakeKnowledgeGraph:
        def __init__(self, cdm_session_factory, *, emb_config):
            captured["knowledge_graph"] = {
                "cdm_session_factory": cdm_session_factory,
                "emb_config": emb_config,
            }

    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraphEmbeddingConfiguration",
        FakeEmbeddingConfiguration,
    )
    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraph", FakeKnowledgeGraph
    )
    adapter = OmopGraphAdapter(
        _engine_with_graph_tables(),
        embedding_backend_factory=lambda: embedding_backend,  # type: ignore[arg-type,return-value]
        resolved_embedding_model=resolved_model,  # type: ignore[arg-type]
        model_backend_factory=lambda: object(),  # type: ignore[arg-type,return-value]
        faiss_cache_dir="faiss-cache",
    )

    knowledge_graph = adapter._get_kg()

    assert isinstance(knowledge_graph, FakeKnowledgeGraph)
    assert captured["embedding_configuration"] == {
        "metric_type": MetricType.COSINE,
        "backend": embedding_backend,
        "resolved_model": resolved_model,
        "write": False,
        "compute_missing_embeddings": False,
        "faiss_cache_dir": "faiss-cache",
    }
    assert captured["knowledge_graph"] == {
        "cdm_session_factory": adapter._cdm_session_factory,
        "emb_config": captured["embedding_configuration_object"],
    }
    assert adapter.embedding_resolver_active is True


def test_invalid_embedding_configuration_falls_back_to_lexical_graph(monkeypatch):
    captured: dict[str, object] = {}

    class FakeKnowledgeGraph:
        def __init__(self, cdm_session_factory, *, emb_config):
            captured.update(cdm_session_factory=cdm_session_factory, emb_config=emb_config)

    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraph", FakeKnowledgeGraph
    )

    def fail_backend():
        raise RuntimeError("store unavailable")

    adapter = OmopGraphAdapter(
        _engine_with_graph_tables(),
        embedding_backend_factory=fail_backend,
        resolved_embedding_model=SimpleNamespace(model="demo-model"),  # type: ignore[arg-type]
    )

    assert isinstance(adapter._get_kg(), FakeKnowledgeGraph)
    assert captured["emb_config"] is None
    assert adapter.embedding_resolver_active is False
    available, detail = adapter.probe()
    assert available is True
    assert detail is not None
    assert "lexical grounding remains available" in detail


def test_probe_reports_a_graph_timeout_as_unavailable(monkeypatch):
    from groundworkers.base.errors import query_timeout_error

    adapter = OmopGraphAdapter(_engine_with_graph_tables())

    def time_out():
        raise query_timeout_error()

    monkeypatch.setattr(adapter._kg, "_build", time_out)

    available, detail = adapter.probe()

    assert available is False
    assert detail is not None and "timed out" in detail


def test_cdm_only_configuration_builds_a_lexical_graph(monkeypatch):
    captured: dict[str, object] = {}

    class FakeKnowledgeGraph:
        def __init__(self, cdm_session_factory, *, emb_config):
            captured.update(cdm_session_factory=cdm_session_factory, emb_config=emb_config)

    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraph", FakeKnowledgeGraph
    )
    adapter = OmopGraphAdapter(_engine_with_graph_tables())

    assert isinstance(adapter._get_kg(), FakeKnowledgeGraph)
    assert captured["emb_config"] is None
    assert adapter.embedding_resolver_active is False
    assert adapter.probe() == (True, None)


def test_graph_rejecting_the_embedding_configuration_keeps_lexical_grounding(monkeypatch):
    """The KG itself can reject an otherwise-constructible embedding configuration.

    That must not fail the whole backend or leave embeddings reported as active.
    """
    attempts: list[object] = []

    class FakeKnowledgeGraph:
        def __init__(self, cdm_session_factory, *, emb_config):
            attempts.append(emb_config)
            if emb_config is not None:
                raise RuntimeError("embedding store has no vectors for demo-model")

    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraph", FakeKnowledgeGraph
    )
    adapter = OmopGraphAdapter(
        _engine_with_graph_tables(),
        embedding_backend_factory=lambda: object(),  # type: ignore[arg-type,return-value]
        resolved_embedding_model=SimpleNamespace(model="demo-model"),  # type: ignore[arg-type]
    )

    assert isinstance(adapter._get_kg(), FakeKnowledgeGraph)
    assert len(attempts) == 2
    assert attempts[1] is None
    assert adapter.embedding_resolver_active is False
    available, detail = adapter.probe()
    assert available is True
    assert detail is not None
    assert "lexical grounding remains available" in detail


def test_embedding_failure_detail_does_not_leak_provider_or_database_secrets():
    detail = OmopGraphAdapter._embedding_failure_detail(
        RuntimeError(
            "connection to postgresql://airflow:sekrit@localhost:15432/db failed; "
            "api_key=sk-abc123"
        )
    )

    assert "sekrit" not in detail
    assert "sk-abc123" not in detail
    assert "RuntimeError" in detail


def test_backend_failure_without_embedding_configuration_still_raises(monkeypatch):
    class FakeKnowledgeGraph:
        def __init__(self, cdm_session_factory, *, emb_config):
            raise RuntimeError("graph unavailable")

    monkeypatch.setattr(
        "groundworkers.adapters.omop_graph.KnowledgeGraph", FakeKnowledgeGraph
    )
    adapter = OmopGraphAdapter(_engine_with_graph_tables())

    available, detail = adapter.probe()
    assert available is False
    assert detail == "omop-graph operation failed with RuntimeError."
    assert adapter.embedding_resolver_active is False


def test_real_knowledge_graph_constructs_with_sqlite_adapter():
    engine = create_engine(
        "sqlite:///:memory:"
    ).execution_options(schema_translate_map={"primary": None, "vocab": None, "results": None})
    from omop_alchemy.cdm.model.vocabulary import Concept
    from omop_graph.extensions.relationship_classification import (
        RelationshipClass,
        RelationshipMapping,
    )

    Concept.__table__.create(engine)
    RelationshipClass.__table__.create(engine)
    RelationshipMapping.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(
            RelationshipClass.__table__.insert(),
            {
                "predicate_kind": "Identity",
                "predicate_subkind": "Exact equivalence",
                "description": "Exact mapping",
                "semantics": "Interchangeable",
                "inference": "Cross-vocabulary linking",
            },
        )
        connection.execute(
                RelationshipMapping.__table__.insert(),
                {
                    "relationship_id": "Maps to",
                    "predicate_kind": "Identity",
                    "predicate_subkind": "Exact equivalence",
                    "direction": None,
                    "generalises": False,
            },
        )
    adapter = OmopGraphAdapter(engine)

    graph = adapter._get_kg()

    assert isinstance(graph, KnowledgeGraph)


def test_real_knowledge_graph_constructs_with_split_sqlite_databases(
    tmp_path: Path,
) -> None:
    stack = build_cdm_stack(sqlite_path=str(tmp_path / "primary.db"))
    stack.connections["vocab"] = ConnectionConfig(
        dialect="sqlite", database_name=str(tmp_path / "vocabulary.db")
    )
    stack.databases["cdm_db"] = CDMDatabaseConfig(
        connection="cdm_main", vocab_connection="vocab"
    )
    resolved = Resolver(stack).resolve_database("cdm_db")
    primary_engine, vocab_engine = create_cdm_engines(resolved, register_claims=False)
    from omop_alchemy.cdm.model.vocabulary import (
        Concept,
        Concept_Class,
        Domain,
        Vocabulary,
    )
    from omop_graph.extensions.relationship_classification import (
        RelationshipClass,
        RelationshipMapping,
    )

    RelationshipClass.__table__.create(primary_engine)
    RelationshipMapping.__table__.create(primary_engine)
    for model in (Concept_Class, Domain, Vocabulary, Concept):
        model.__table__.create(vocab_engine)
    with primary_engine.begin() as connection:
        connection.execute(
            RelationshipClass.__table__.insert(),
            {
                "predicate_kind": "Identity",
                "predicate_subkind": "Exact equivalence",
                "description": "Exact mapping",
                "semantics": "Interchangeable",
                "inference": "Cross-vocabulary linking",
            },
        )
        connection.execute(
            RelationshipMapping.__table__.insert(),
            {
                "relationship_id": "Maps to",
                "predicate_kind": "Identity",
                "predicate_subkind": "Exact equivalence",
                "direction": None,
                "generalises": False,
            },
        )
    session_factory = cdm_sessionmaker(
        resolved, primary=primary_engine, vocab=vocab_engine
    )

    try:
        available, detail = OmopGraphAdapter(primary_engine).probe()
        assert available is False
        assert detail is not None and "vocabulary on its own database" in detail
        with pytest.raises(RuntimeError, match="vocabulary on its own database"):
            DomainNameResolver(primary_engine).known_domains()
        graph = OmopGraphAdapter(session_factory)._get_kg()
        assert isinstance(graph, KnowledgeGraph)
        from omop_alchemy.cdm.model.vocabulary import Concept_Ancestor

        Concept_Ancestor.__table__.create(vocab_engine)
        with vocab_engine.begin() as connection:
            connection.execute(
                Concept.__table__.insert(),
                {
                    "concept_id": 101,
                    "concept_name": "Drug",
                    "domain_id": "Drug",
                    "vocabulary_id": "RxNorm",
                    "concept_class_id": "Clinical Drug",
                    "standard_concept": "S",
                    "concept_code": "101",
                    "valid_start_date": date(2000, 1, 1),
                    "valid_end_date": date(2099, 12, 31),
                },
            )
            connection.execute(
                Concept_Ancestor.__table__.insert(),
                {
                    "descendant_concept_id": 101,
                    "ancestor_concept_id": 202,
                    "min_levels_of_separation": 0,
                    "max_levels_of_separation": 0,
                },
            )
            connection.execute(
                Concept_Class.__table__.insert(),
                {
                    "concept_class_id": "Clinical Drug",
                    "concept_class_name": "Clinical Drug",
                    "concept_class_concept_id": 1,
                },
            )
        routed = OmopGraphAdapter(session_factory)
        assert (
            routed.ancestor_rows([101], max_separation=0)[0]["ancestor_concept_id"]
            == 202
        )
        routed.validate_ancestor_constraints(["Clinical Drug"], None)
    finally:
        primary_engine.dispose()
        if vocab_engine is not primary_engine:
            vocab_engine.dispose()


def test_match_kind_names_are_keyed_off_the_upstream_enum():
    from omop_graph.graph.model.matches import LabelMatchKind

    assert OmopGraphAdapter._label_match_kind_name(LabelMatchKind.EXACT) == "EXACT"
    assert OmopGraphAdapter._label_match_kind_name(LabelMatchKind.STARTS_WITH) == "STARTS_WITH"
    assert OmopGraphAdapter._label_match_kind_name(LabelMatchKind.FTS) == "FULLTEXT"
    assert OmopGraphAdapter._label_match_kind_name(LabelMatchKind.PARTIAL) == "PARTIAL"
    assert (
        OmopGraphAdapter._label_match_kind_name(LabelMatchKind.EMBEDDING)
        == "EMBEDDING_NEAREST"
    )
    # Every upstream member is mapped, so a new tier cannot silently stringify.
    assert set(OmopGraphAdapter._MATCH_KIND_NAMES) == set(LabelMatchKind)


def test_wrap_graph_error_does_not_special_case_parentless_not_implemented():
    wrapped = OmopGraphAdapter._wrap_graph_error(
        NotImplementedError("Grounding without parent_ids is not supported."),
        default_code="QUERY_ERROR",
    )

    assert wrapped.code == "QUERY_ERROR"
    assert wrapped.message == (
        "omop-graph operation failed with NotImplementedError."
    )


def test_wrap_graph_error_classifies_primary_database_outage_before_setup_text():
    outage = OperationalError("select", {}, ConnectionError("server unavailable"))
    wrapped = OmopGraphAdapter._wrap_graph_error(outage, default_code="QUERY_ERROR")

    assert wrapped.code == "BACKEND_UNAVAIL"
    assert "database is unavailable" in wrapped.message


def test_wrap_graph_error_maps_upstream_concept_and_unsupported_errors():
    from omop_graph.graph.capabilities.concepts import UnknownConceptError
    from omop_graph.oaklib_interface.unsupported import (
        OMOPUnsupportedError,
        unsupported,
    )

    @unsupported("No OMOP equivalent.")
    def unsupported_method():
        pass

    missing = OmopGraphAdapter._wrap_graph_error(
        UnknownConceptError([404]), default_code="QUERY_ERROR"
    )
    unsupported = OmopGraphAdapter._wrap_graph_error(
        OMOPUnsupportedError(unsupported_method), default_code="QUERY_ERROR"
    )

    assert missing.code == "NOT_FOUND"
    assert "404" in missing.message
    assert unsupported.code == "INVALID_INPUT"
    assert "not supported" in unsupported.message


def test_shortest_paths_uses_v5_search_and_normalizes_paths(monkeypatch):
    from omop_graph.extensions.relationship_classification import PredicateKind

    edge = SimpleNamespace(
        subject=SimpleNamespace(concept_id=11),
        object=SimpleNamespace(concept_id=12),
        predicate="Maps to",
    )
    graph = SimpleNamespace(
        predicate_kind=lambda _predicate: PredicateKind.IDENTITY,
    )
    captured = {}

    def search(kg, source, target, *, edge_filter, max_depth):
        captured.update(
            kg=kg,
            source=source,
            target=target,
            edge_filter=edge_filter,
            max_depth=max_depth,
        )
        return [SimpleNamespace(steps=(edge,))], SimpleNamespace(terminated_reason="found")

    adapter = OmopGraphAdapter(_engine_with_graph_tables())
    monkeypatch.setattr(adapter, "_get_kg", lambda: graph)
    monkeypatch.setattr("groundworkers.adapters.omop_graph.find_shortest_paths", search)

    result = adapter.shortest_paths(
        11,
        12,
        max_depth=3,
        predicate_kinds=frozenset({PredicateKind.IDENTITY}),
        within_domain=False,
    )

    assert captured["kg"] is graph
    assert (captured["source"], captured["target"], captured["max_depth"]) == (11, 12, 3)
    assert captured["edge_filter"].predicate_kinds == frozenset({PredicateKind.IDENTITY})
    assert captured["edge_filter"].within_domain is False
    assert result == [[{
        "subject_id": 11,
        "object_id": 12,
        "predicate": "Maps to",
        "predicate_kind": "IDENTITY",
    }]]


def test_shortest_paths_default_filter_omits_metadata(monkeypatch):
    from omop_graph.extensions.relationship_classification import PredicateKind

    captured = {}
    graph = SimpleNamespace(predicate_kind=lambda _predicate: PredicateKind.METADATA)

    def search(_kg, _source, _target, *, edge_filter, max_depth):
        captured["edge_filter"] = edge_filter
        return [], SimpleNamespace(terminated_reason="not_found")

    adapter = OmopGraphAdapter(_engine_with_graph_tables())
    monkeypatch.setattr(adapter, "_get_kg", lambda: graph)
    monkeypatch.setattr("groundworkers.adapters.omop_graph.find_shortest_paths", search)

    adapter.shortest_paths(1, 2, max_depth=3, within_domain=False)

    assert PredicateKind.METADATA not in captured["edge_filter"].predicate_kinds


def test_edges_are_not_filtered_by_domain(monkeypatch):
    # Procedure attributes cross domains (Has method -> Observation, Has dir
    # proc site -> Spec Anatomic Site); a same-domain filter hides them all.
    captured: dict[str, object] = {}

    class FakeKnowledgeGraph:
        def edges(self, concept_ids, **kwargs):
            captured.update(kwargs)
            return ()

    adapter = OmopGraphAdapter(_engine_with_graph_tables())
    monkeypatch.setattr(adapter, "_get_kg", lambda: FakeKnowledgeGraph())

    adapter.edges(40482788, direction="out", active_only=True)

    assert captured["edge_filter"].within_domain is False


def test_edge_defaults_omit_metadata_and_empty_kind_filter_selects_nothing(monkeypatch):
    from omop_graph.extensions.relationship_classification import PredicateKind

    captured = []

    class FakeKnowledgeGraph:
        def edges(self, concept_ids, **kwargs):
            captured.append(kwargs["edge_filter"])
            return ()

    adapter = OmopGraphAdapter(_engine_with_graph_tables())
    monkeypatch.setattr(adapter, "_get_kg", lambda: FakeKnowledgeGraph())

    adapter.edges(100, direction="out", active_only=True)
    adapter.edges(
        100,
        direction="out",
        predicate_kinds=frozenset(),
        active_only=True,
    )

    assert PredicateKind.METADATA not in captured[0].predicate_kinds
    assert captured[1].predicate_kinds == frozenset()


def test_named_relationship_filter_allows_metadata_kind(monkeypatch):
    captured = []

    class FakeKnowledgeGraph:
        def edges(self, concept_ids, **kwargs):
            captured.append(kwargs["edge_filter"])
            return ()

    adapter = OmopGraphAdapter(_engine_with_graph_tables())
    monkeypatch.setattr(adapter, "_get_kg", lambda: FakeKnowledgeGraph())

    adapter.edges(
        100,
        direction="out",
        relationship_ids=["Has Module"],
        active_only=False,
    )

    assert captured[0].predicate_kinds is None
    assert captured[0].predicate_ids == frozenset({"Has Module"})


def _engine_with_graph_tables():
    from omop_alchemy.cdm.model.vocabulary import Concept
    from omop_graph.extensions.relationship_classification import (
        RelationshipClass,
        RelationshipMapping,
    )

    engine = create_engine("sqlite:///:memory:").execution_options(
        schema_translate_map={"primary": None, "vocab": None, "results": None}
    )
    Concept.__table__.create(engine)
    RelationshipClass.__table__.create(engine)
    RelationshipMapping.__table__.create(engine)
    return engine
