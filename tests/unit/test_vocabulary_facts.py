import pytest
from oa_configurator import Role
from sqlalchemy import create_engine

from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.base.errors import GroundworkersError
from groundworkers.services.graph import GraphService
from groundworkers.services.vocab import VocabService, VocabularyConceptFacts


@pytest.fixture
def vocabulary():
    engine = create_engine("duckdb:///:memory:").execution_options(
        schema_translate_map={Role.VOCAB.value: "terms"}
    )
    statements = (
        "create schema terms",
        """create table terms.concept (
            concept_id integer, domain_id varchar, standard_concept varchar,
            invalid_reason varchar
        )""",
        """insert into terms.concept values
            (1, 'Observation', 'S', NULL), (2, 'Observation', NULL, ''),
            (3, 'Condition', 'S', 'D')""",
        """create table terms.concept_ancestor (
            ancestor_concept_id integer, descendant_concept_id integer
        )""",
        "insert into terms.concept_ancestor values (1, 1), (1, 2)",
        """create table terms.concept_relationship (
            concept_id_1 integer, concept_id_2 integer, relationship_id varchar,
            invalid_reason varchar
        )""",
        """insert into terms.concept_relationship values
            (1, 2, 'Has Answer', NULL), (1, 4, 'Has Answer', ''),
            (1, 3, 'Has Answer', 'D'), (1, 6, 'Maps to', NULL)""",
        """create table terms.relationship (
            relationship_id varchar, reverse_relationship_id varchar,
            relationship_concept_id integer
        )""",
        """insert into terms.relationship values
            ('Due to of', 'Has due to', 44818878),
            ('Has due to', 'Due to of', 44818780)""",
        "create table terms.domain (domain_id varchar, domain_concept_id integer)",
        "insert into terms.domain values ('Condition', 19)",
    )
    with engine.begin() as connection:
        for statement in statements:
            connection.exec_driver_sql(statement)
    cdm = CDMAdapter(engine)
    try:
        yield VocabService(cdm), GraphService(OmopGraphAdapter(cdm.session_factory))
    finally:
        cdm.close()


def test_concept_facts_keep_active_and_standard_independent(vocabulary):
    vocab, _ = vocabulary
    assert vocab.concept_facts([1, 2, 3, 100]) == {
        1: VocabularyConceptFacts("Observation", True, True),
        2: VocabularyConceptFacts("Observation", True, False),
        3: VocabularyConceptFacts("Condition", False, True),
    }


def test_stored_ancestor_pairs_and_relationship_metadata(vocabulary):
    vocab, graph = vocabulary
    assert graph.has_ancestor(2, 1)
    assert graph.has_ancestor(1, 1)
    assert not graph.has_ancestor(1, 2)
    assert not graph.has_ancestor(100, 1)
    assert vocab.reverse_relationship_concept_id(44818878) == 44818780
    assert vocab.reverse_relationship_concept_id(44818780) == 44818878
    assert vocab.reverse_relationship_concept_id(100) is None
    assert vocab.domain_concept_id("Condition") == 19
    assert vocab.domain_concept_id("Unknown") is None


def test_answer_lookup_returns_all_active_outbound_targets(vocabulary):
    vocab, _ = vocabulary
    assert vocab.answer_concept_ids(1) == frozenset({2, 4})
    assert vocab.answer_concept_ids(2) == frozenset()


def test_answer_query_failure_is_distinct_from_empty_list():
    engine = create_engine("sqlite:///:memory:")
    try:
        with pytest.raises(GroundworkersError, match="Vocabulary lookup failed"):
            VocabService(CDMAdapter(engine)).answer_concept_ids(1)
    finally:
        engine.dispose()
