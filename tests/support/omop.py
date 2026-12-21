"""SQLAlchemy test engines routed through OMOP 2.0 role tags."""

from collections.abc import Iterable

from omop_graph.extensions.relationship_classification import (
    RelationshipClass,
    RelationshipMapping,
)
from sqlalchemy.engine import Engine


def route_sqlite_omop_roles(engine: Engine) -> Engine:
    """Route OMOP roles to SQLite's default database for lightweight tests."""

    return engine.execution_options(
        schema_translate_map={
            "primary": None,
            "vocab": None,
            "results": None,
        }
    )


def seed_relationship_classification(
    engine: Engine, relationship_ids: Iterable[str]
) -> None:
    """Create the omop-graph classification tables and classify each relationship.

    Parameters
    ----------
    engine : Engine
        Engine that holds the primary role.
    relationship_ids : Iterable[str]
        Relationships to classify as ``Association`` / ``Therapeutic``.
    """
    RelationshipClass.__table__.create(engine)
    RelationshipMapping.__table__.create(engine)
    with engine.begin() as connection:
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
            [
                {
                    "relationship_id": relationship_id,
                    "predicate_kind": "Association",
                    "predicate_subkind": "Therapeutic",
                    "direction": None,
                    "generalises": False,
                }
                for relationship_id in relationship_ids
            ],
        )
