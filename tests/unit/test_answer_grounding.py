from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from oa_configurator import Role
from omop_alchemy.cdm.query import ConceptFilter
from omop_emb import EmbeddingRole
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.reasoning.resolvers.resolvers import (
    ExactLabelResolver,
    ExactSynonymResolver,
)
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

from groundworkers.adapters.omop_emb import OmopEmbAdapter
from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.answer_grounding import AnswerGrounding
from groundworkers.services.graph import GraphService
from groundworkers.services.grounding import ConceptGroundingService
from groundworkers.services.vocab import VocabService
from groundworkers.tools.resolver_tools import register_resolver_tools


@pytest.fixture
def cdm(vocabulary_cdm):
    statements = (
        """insert into terms.concept values
            (1, 'Question', 'Q1', 'TEST', 'Observation', 'Question', 'S', NULL),
            (2, 'Unlisted question', 'Q2', 'TEST', 'Observation', 'Question', 'S', NULL),
            (3, 'Deprecated question', 'Q3', 'TEST', 'Observation', 'Question', 'S', 'D'),
            (11, 'Nonreactive', 'NR', 'TEST', 'Meas Value', 'Answer', 'S', ''),
            (12, 'Reactive', 'R', 'TEST', 'Meas Value', 'Answer', 'S', NULL),
            (13, 'R', 'OTHER', 'TEST', 'Observation', 'Answer', 'S', NULL),
            (14, 'Preferred name', 'P', 'ALT', 'Observation', 'Answer', 'C', NULL),
            (15, 'Source answer', 'AB1', 'TEST', 'Observation', 'Answer', NULL, NULL),
            (16, '1', 'ONE', 'TEST', 'Observation', 'Answer', 'S', 'U'),
            (99, 'Outside', 'OUT', 'TEST', 'Observation', 'Answer', 'S', NULL)""",
        """insert into terms.concept_relationship values
            (1, 11, 'Has Answer', NULL), (1, 12, 'Has Answer', ' '),
            (1, 13, 'Has Answer', NULL), (1, 14, 'Has Answer', NULL),
            (1, 15, 'Has Answer', NULL), (1, 16, 'Has Answer', NULL),
            (1, 99, 'Has Answer', 'D'), (1, 99, 'Maps to', NULL),
            (2, 99, 'Has Answer', 'U'), (3, 11, 'Has Answer', NULL),
            (99, 1, 'Has Answer', NULL), (15, 99, 'Maps to', NULL)""",
        """create table terms.concept_synonym (
            concept_id integer, concept_synonym_name varchar
        )""",
        """insert into terms.concept_synonym values
            (11, 'Not reacting'), (13, 'Reactive'), (14, 'Shared'), (15, 'Shared')""",
        "create table terms.domain (domain_id varchar, domain_name varchar)",
        "insert into terms.domain values ('Observation', 'Observation'), ('Meas Value', 'Measurement Value')",
    )
    with vocabulary_cdm.engine.begin() as conn:
        for statement in statements:
            conn.exec_driver_sql(statement)
    return vocabulary_cdm


def _service(cdm, embeddings=None):
    return ConceptGroundingService(
        GraphService(OmopGraphAdapter(cdm.session_factory)),
        answers=AnswerGrounding(VocabService(cdm), embeddings),
    )


def _server(cdm, embeddings=None):
    server = GroundworkersMCPServer("test")
    register_resolver_tools(server, _service(cdm, embeddings))
    return server


def _ground(cdm, query, question=1, **kwargs):
    return _server(cdm).call(
        "concept_ground",
        query=query,
        question_concept_id=question,
        include_embedding=False,
        **kwargs,
    )


def _ids(result, *, field="results"):
    return [term["concept_id"] for term in result[field]]


@pytest.mark.parametrize(
    ("query", "step", "resolver", "expected"),
    [
        ("rEaCtIvE", "name", ExactLabelResolver(), {12}),
        ("sHaReD", "synonym", ExactSynonymResolver(), {14, 15}),
    ],
)
def test_match_within_agrees_with_exact_resolvers(cdm, query, step, resolver, expected):
    with cdm.engine.begin() as conn:
        conn.exec_driver_sql(
            """create table terms.relationship_class (
            predicate_kind text, predicate_subkind text, description text,
            semantics text, inference text)"""
        )
        conn.exec_driver_sql(
            """insert into terms.relationship_class values
            ('Identity', 'Exact equivalence', 'Exact mapping',
             'Interchangeable', 'Cross-vocabulary linking')"""
        )
        conn.exec_driver_sql(
            """create table terms.relationship_mapping (
            relationship_id text, predicate_kind text, predicate_subkind text,
            direction text, generalises boolean, companion_of text)"""
        )
        conn.exec_driver_sql(
            """insert into terms.relationship_mapping values
            ('Maps to', 'Identity', 'Exact equivalence', NULL, false, NULL)"""
        )
        conn.exec_driver_sql(
            """insert into terms.concept values
            (98, 'Reactive', 'OUTSIDE', 'TEST', 'Meas Value', 'Answer', 'S', NULL)"""
        )
        conn.exec_driver_sql("insert into terms.concept_synonym values (98, 'Shared')")

    vocab = VocabService(cdm)
    ids = vocab.question_answer_concept_ids(1)
    assert ids is not None
    filters = ConceptFilter(concept_ids=tuple(sorted(ids)))
    graph = KnowledgeGraph(
        sessionmaker(
            cdm.engine.execution_options(
                schema_translate_map={
                    Role.PRIMARY.value: "terms",
                    Role.VOCAB.value: "terms",
                }
            )
        )
    )
    queries = []

    def record_query(_conn, _cursor, statement, _parameters, _context, _executemany):
        queries.append(statement)

    event.listen(cdm.engine, "before_cursor_execute", record_query)
    try:
        match = vocab.match_within(query, filters)
    finally:
        event.remove(cdm.engine, "before_cursor_execute", record_query)

    assert len(queries) == 1
    assert "concept_synonym" in queries[0]
    assert match.step == step
    assert {term.concept["concept_id"] for term in match.matched_terms} == expected
    assert {
        hit.concept_id for hit in resolver.resolve(graph, query, filters)
    } == expected
    assert {hit.concept_id for hit in resolver.resolve(graph, query)} == expected | {98}


@pytest.mark.parametrize(
    ("query", "expected_id", "step"),
    [
        (" R ", 12, "code"),
        ("rEaCtIvE", 12, "name"),
        ("Not reacting", 11, "synonym"),
        ("non-reactive.", 11, "normalized"),
        ("NOT  REACTING.", 11, "normalized"),
        ("Source answer", 15, "name"),
    ],
)
def test_answer_match_uses_highest_lexical_step(cdm, query, expected_id, step):
    result = _ground(cdm, query)
    assert set(result) == {
        "query",
        "results",
        "review_candidates",
        "grounding_explanation",
        "status",
        "exhausted_tiers",
        "short_circuited",
    }
    assert result["query"] == query.strip()
    assert result["status"] == "ok"
    assert result["exhausted_tiers"] == []
    assert result["short_circuited"] is False
    assert _ids(result) == [expected_id]
    assert result["review_candidates"] is None
    explanation = result["grounding_explanation"]
    assert explanation["question_concept_id"] == 1
    assert "answer_status" not in explanation
    assert explanation["reason"] is None
    assert explanation["match_step"] == step
    assert explanation["eligible_answer_count"] == 5
    assert not explanation["used_embedding"]
    if expected_id == 15:
        assert not result["results"][0]["standard_concept"]


@pytest.mark.parametrize("question", [3, 100])
def test_unknown_or_inactive_question_returns_not_found(cdm, question):
    assert _ground(cdm, "Nonreactive", question) == {
        "error": True,
        "code": "NOT_FOUND",
        "message": f"Question concept {question} was not found.",
        "target": "question_concept_id",
        "hint": "Use the concept ID of a question in the loaded vocabulary.",
        "retryable": False,
    }


def test_known_question_without_active_list_has_no_candidates(cdm):
    result = _ground(cdm, "Outside", 2)
    assert _ids(result) == []
    assert result["review_candidates"] is None
    assert result["status"] == "no_match"
    assert result["grounding_explanation"]["reason"] == "no_answer_list"
    assert result["grounding_explanation"]["eligible_answer_count"] == 0


def test_answer_list_lookup_failure_uses_tool_error_response(cdm):
    with cdm.engine.begin() as conn:
        conn.exec_driver_sql("drop table terms.concept_relationship")
    assert _ground(cdm, "Reactive") == {
        "error": True,
        "code": "QUERY_ERROR",
        "message": "Vocabulary lookup failed with ProgrammingError.",
        "target": None,
        "hint": None,
        "retryable": False,
    }


@pytest.mark.parametrize("query", ["unclear answer", "-1", "AB-1", "ab1", "Outside"])
def test_unmatched_answer_lists_only_eligible_members_in_stable_order(cdm, query):
    result = _ground(cdm, query, limit=3)
    assert result["status"] == "no_match"
    assert _ids(result) == []
    assert _ids(result, field="review_candidates") == [11, 12, 13]
    explanation = result["grounding_explanation"]
    assert explanation["reason"] == "no_matching_answer"
    assert explanation["match_step"] is None
    assert explanation["eligible_answer_count"] == 5


def test_lexical_tie_is_ambiguous_even_at_limit_one(cdm):
    result = _ground(cdm, "Shared", limit=1)
    assert _ids(result) == [14]
    assert result["status"] == "ambiguous"
    assert result["grounding_explanation"]["match_step"] == "synonym"
    assert result["grounding_explanation"]["eligible_answer_count"] == 5


def test_answer_filters_narrow_the_list_and_keep_real_flags(cdm):
    classified = _ground(cdm, "Preferred name", vocabulary_id="ALT", standard_only=True)
    assert _ids(classified) == [14]
    assert classified["results"][0]["classification_concept"]
    assert not classified["results"][0]["standard_concept"]
    assert classified["grounding_explanation"]["eligible_answer_count"] == 1
    by_domain = _ground(cdm, "unknown", domain_id="measurement value")
    assert by_domain["status"] == "no_match"
    assert _ids(by_domain) == []
    assert _ids(by_domain, field="review_candidates") == [11, 12]
    by_flag = _ground(cdm, "unknown", standard_only=True, active_only=True)
    assert by_flag["status"] == "no_match"
    assert _ids(by_flag) == []
    assert _ids(by_flag, field="review_candidates") == [11, 12, 13, 14]
    including_retired = _ground(cdm, "unknown", active_only=False)
    assert including_retired["status"] == "no_match"
    assert _ids(including_retired) == []
    assert _ids(including_retired, field="review_candidates") == [11, 12, 13, 14, 15, 16]
    assert including_retired["grounding_explanation"]["eligible_answer_count"] == 6

    filtered = _ground(cdm, "Reactive", vocabulary_id="MISSING")
    assert _ids(filtered) == []
    assert filtered["review_candidates"] is None
    assert filtered["status"] == "no_match"
    assert filtered["grounding_explanation"]["reason"] == "no_matching_answer"
    assert filtered["grounding_explanation"]["eligible_answer_count"] == 0
    assert "filters" in filtered["grounding_explanation"]["reason_detail"]


@pytest.mark.parametrize(
    ("kwargs", "target"),
    [({"question": 0}, "question_concept_id"), ({"parent_ids": [1]}, "parent_ids")],
)
def test_invalid_question_arguments(cdm, kwargs, target):
    result = _ground(cdm, "Reactive", **kwargs)
    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert result["target"] == target


def test_answer_grounding_accepts_empty_parent_ids(cdm):
    result = _ground(cdm, "Reactive", parent_ids=[])
    assert _ids(result) == [12]
    assert result["status"] == "ok"
    assert result["grounding_explanation"]["parent_ids_source"] == "none"

    direct = _service(cdm).ground(
        "Reactive",
        question_concept_id=1,
        limit=1,
        domain=None,
        vocabulary_id=None,
        parent_ids=(),
    )
    assert _ids(direct) == [12]
    assert direct["grounding_explanation"]["answer_status"] == "ok"


@pytest.mark.parametrize(
    ("query", "status", "expected_ids"),
    [
        ("Shared", "ambiguous", (14, 15)),
        ("unclear", "no_match", (11, 12, 13, 14, 15)),
    ],
)
def test_embedding_reranks_only_requested_members(
    cdm, monkeypatch, query, status, expected_ids
):
    reader = Mock()
    reader.get_embeddings_by_concept_ids.return_value = {
        14: np.array([0.0, 1.0]),
        15: np.array([0.8, 0.6]),
        99: np.array([1.0, 0.0]),
    }
    model = SimpleNamespace(
        model="fixture",
        provider="ollama",
        embed_texts=Mock(return_value=[[1.0, 0.0]]),
        async_embed_texts=AsyncMock(return_value=[[1.0, 0.0]]),
    )
    adapter = OmopEmbAdapter(
        backend_factory=Mock(), backend_type=None, model_backend_factory=lambda: model
    )
    monkeypatch.setattr(
        adapter,
        "_resolve_model_record",
        lambda _: SimpleNamespace(model_name="fixture", provider_type="ollama"),
    )
    monkeypatch.setattr(adapter, "_build_reader", lambda _: reader)
    result = _server(cdm, adapter).call(
        "concept_ground", query=query, question_concept_id=1, limit=2
    )
    assert result["status"] == status
    if status == "no_match":
        assert _ids(result) == []
        assert _ids(result, field="review_candidates") == [15, 14]
    else:
        assert _ids(result) == [15, 14]
        assert result["review_candidates"] is None
    assert result["grounding_explanation"]["used_embedding"]
    model.async_embed_texts.assert_awaited_once_with([query], role=EmbeddingRole.QUERY)
    model.embed_texts.assert_not_called()
    reader.get_embeddings_by_concept_ids.assert_called_once_with(expected_ids)

    direct = _service(cdm, adapter).ground(
        query, question_concept_id=1, limit=2, domain=None, vocabulary_id=None
    )
    assert _ids(direct) == [15, 14]
    assert direct["grounding_explanation"]["answer_status"] == status
    model.embed_texts.assert_called_once()
    direct_ids = (11, 12, 13, 14, 15, 16) if status == "no_match" else expected_ids
    assert reader.get_embeddings_by_concept_ids.call_args_list[1].args == (direct_ids,)
    reader.get_nearest_concepts.assert_not_called()


def test_unavailable_embeddings_leave_review_candidates_in_stable_order(cdm):
    embeddings = Mock()
    embeddings.has_model_backend.return_value = True
    embeddings.async_score_concept_vectors = AsyncMock(
        side_effect=GroundworkersError("BACKEND_UNAVAIL", "Embeddings are unavailable.")
    )
    result = _server(cdm, embeddings).call(
        "concept_ground", query="Shared", question_concept_id=1
    )
    assert _ids(result) == [14, 15]
    assert result["status"] == "ambiguous"
    explanation = result["grounding_explanation"]
    assert not explanation["used_embedding"]
    assert explanation["embedding_tier_detail"] == "Embeddings are unavailable."
    assert result["warnings"] == ["Embeddings are unavailable."]
