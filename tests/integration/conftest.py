import os

import pytest

from tests.support.integration import load_graph_adapter


def _integration_prerequisite_failure(message, error=None):
    if os.getenv("GROUNDWORKERS_REQUIRE_INTEGRATION") == "1":
        if error is not None:
            raise error
        raise AssertionError(message)
    pytest.skip(message)


def _load_graph_adapter():
    return load_graph_adapter(_integration_prerequisite_failure)


def _require_seeded_concepts(adapter, concept_ids):
    missing = [
        concept_id
        for concept_id in concept_ids
        if adapter.get_concept(concept_id) is None
    ]
    if missing:
        raise AssertionError(f"required OMOP fixture concepts are missing: {missing}")


@pytest.fixture
def graph_adapter():
    return _load_graph_adapter()
