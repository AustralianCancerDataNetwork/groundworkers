from __future__ import annotations

import pytest

from tests.support.pack_concepts import (
    concept_entries_for_graph,
    is_seeded_fixture,
    pack_concept_references,
    validate_pack_concept_snapshot,
)


@pytest.mark.optional_integration
def test_every_named_pack_concept_is_standard_and_valid(graph_adapter):
    """Check pack concept references against the live released vocabulary."""
    if is_seeded_fixture(graph_adapter):
        pytest.skip("pack concepts are checked against a released vocabulary, not the CI fixture")

    references = pack_concept_references()
    live_snapshot = {"concepts": concept_entries_for_graph(graph_adapter, references)}
    errors = validate_pack_concept_snapshot(references, live_snapshot)
    assert not errors, "\n".join(errors)
