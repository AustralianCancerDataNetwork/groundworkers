from __future__ import annotations

from datetime import date

import pytest
from oa_configurator import CDMDatabaseConfig, ConnectionConfig, Resolver
from omop_alchemy.cdm.model.vocabulary import Concept, Concept_Relationship
from omop_alchemy.config import create_cdm_engines
from omop_alchemy.cross_database import cdm_sessionmaker
from omop_graph.extensions.relationship_classification import (
    RelationshipClass,
    RelationshipMapping,
)

from groundworkers.services.graph import GraphService
from tests.support.stack_config import build_cdm_stack


@pytest.mark.parametrize("split", [False, True])
def test_classified_edges_use_canonical_nested_concept_payload(
    tmp_path, split: bool
) -> None:
    stack = build_cdm_stack(sqlite_path=str(tmp_path / "primary.db"))
    if split:
        stack.connections["vocab_db"] = ConnectionConfig(
            dialect="sqlite", database_name=str(tmp_path / "vocabulary.db")
        )
        stack.databases["cdm_db"] = CDMDatabaseConfig(
            connection="cdm_main", vocab_connection="vocab_db"
        )
    resolved = Resolver(stack).resolve_database("cdm_db")
    primary, vocab = create_cdm_engines(resolved, register_claims=False)
    RelationshipClass.__table__.create(primary)
    RelationshipMapping.__table__.create(primary)
    Concept.__table__.create(vocab)
    Concept_Relationship.__table__.create(vocab)
    with primary.begin() as connection:
        connection.execute(
            RelationshipClass.__table__.insert(),
            {
                "predicate_kind": "Association",
                "predicate_subkind": "Therapeutic",
                "description": "Therapeutic association",
                "semantics": "Associated",
                "inference": "None",
            },
        )
        connection.execute(
            RelationshipMapping.__table__.insert(),
            {
                "relationship_id": "Has therapeutic ingredient",
                "predicate_kind": "Association",
                "predicate_subkind": "Therapeutic",
                "direction": None,
                "generalises": False,
            },
        )
    with vocab.begin() as connection:
        connection.execute(
            Concept.__table__.insert(),
            {
                "concept_id": 2,
                "concept_name": "Target",
                "domain_id": "Condition",
                "vocabulary_id": "SNOMED",
                "concept_class_id": "Clinical Finding",
                "standard_concept": "S",
                "concept_code": "2",
                "valid_start_date": date(2000, 1, 1),
                "valid_end_date": date(2099, 12, 31),
            },
        )
        connection.execute(
            Concept_Relationship.__table__.insert(),
            {
                "concept_id_1": 1,
                "concept_id_2": 2,
                "relationship_id": "Has therapeutic ingredient",
                "valid_start_date": date(2000, 1, 1),
                "valid_end_date": date(2099, 12, 31),
            },
        )

    session_factory = cdm_sessionmaker(resolved, primary=primary, vocab=vocab)
    try:
        with session_factory() as session:
            rows = GraphService._query_classified_edges(
                session,
                1,
                "Association",
                None,
                False,
                10,
                outbound=True,
            )
        assert rows == [
            {
                "relationship_id": "Has therapeutic ingredient",
                "predicate_subkind": "Therapeutic",
                "other_concept_id": 2,
                "relationship_valid": True,
            }
        ]
        class Adapter:
            def get_concept(self, concept_id):
                return {"concept_id": concept_id}

            def concept_views(self, concept_ids):
                return {
                    2: {
                        "concept_id": 2,
                        "concept_name": "Target",
                        "vocabulary_id": "SNOMED",
                        "domain_id": "Condition",
                        "concept_code": "2",
                        "concept_class_id": "Clinical Finding",
                        "standard_concept": True,
                        "classification_concept": False,
                        "is_active": True,
                        "valid_start_date": "2000-01-01",
                        "valid_end_date": "2099-12-31",
                        "invalid_reason": None,
                    }
                }

        class Cdm:
            def session(self):
                return session_factory()

        result = GraphService(Adapter(), Cdm()).get_associations(
            1, direction="out", active_only=False
        )
        assert result["outbound"] == [
            {
                "relationship_id": "Has therapeutic ingredient",
                "predicate_subkind": "Therapeutic",
                "target_concept": {
                    "concept_id": 2,
                    "concept_name": "Target",
                    "vocabulary_id": "SNOMED",
                    "domain_id": "Condition",
                    "concept_code": "2",
                    "concept_class_id": "Clinical Finding",
                    "standard_concept": True,
                    "classification_concept": False,
                    "is_active": True,
                    "valid_start_date": "2000-01-01",
                    "valid_end_date": "2099-12-31",
                    "invalid_reason": None,
                },
                "relationship_valid": True,
            }
        ]
    finally:
        primary.dispose()
        if vocab is not primary:
            vocab.dispose()
