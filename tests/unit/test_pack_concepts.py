from __future__ import annotations

from tests.support.pack_concepts import (
    REGENERATE_COMMAND,
    SCHEMA,
    PackConceptReference,
    load_snapshot,
    pack_concept_references,
    validate_pack_concept_snapshot,
)


def test_bundled_pack_references_are_covered_by_valid_snapshot():
    references = pack_concept_references()
    assert references
    snapshot = load_snapshot()

    assert snapshot["schema"] == SCHEMA
    assert validate_pack_concept_snapshot(references, snapshot) == []


def test_snapshot_errors_name_the_pack_and_concept_id():
    reference = PackConceptReference("example-pack", 1234567, "Example concept")
    errors = validate_pack_concept_snapshot([reference], {"concepts": {}})

    assert len(errors) == 1
    assert "example-pack" in errors[0]
    assert "1234567" in errors[0]
    assert REGENERATE_COMMAND in errors[0]


def test_snapshot_rejects_nonstandard_or_invalid_concepts():
    references = [PackConceptReference("example-pack", 1234567, "Example concept")]
    snapshot = {
        "concepts": {
            "1234567": {
                "concept_name": "Example concept",
                "vocabulary_id": "SNOMED",
                "standard_concept": False,
                "invalid_reason": "D",
            }
        }
    }

    errors = validate_pack_concept_snapshot(references, snapshot)
    assert len(errors) == 1
    assert "example-pack" in errors[0]
    assert "1234567" in errors[0]


def test_snapshot_rejects_name_mismatch_and_stale_ids():
    references = [PackConceptReference("example-pack", 1234567, "Expected name")]
    snapshot = {
        "concepts": {
            "1234567": {
                "concept_name": "Completely unrelated",
                "vocabulary_id": "SNOMED",
                "standard_concept": True,
                "invalid_reason": None,
            },
            "7654321": {"missing": True},
        }
    }

    errors = validate_pack_concept_snapshot(references, snapshot)
    assert any("example-pack" in error and "1234567" in error and "name mismatch" in error for error in errors)
    assert any("7654321" in error and REGENERATE_COMMAND in error for error in errors)
