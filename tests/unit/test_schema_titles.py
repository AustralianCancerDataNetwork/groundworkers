"""Generated schema titles are dropped from MCP input schemas; written ones stay."""

from __future__ import annotations

from groundworkers.base.server import _without_generated_titles


def test_drops_titles_pydantic_generates_from_names() -> None:
    schema = {
        "title": "concept_getArguments",
        "type": "object",
        "properties": {
            "concept_id": {"title": "Concept Id", "type": "integer"},
            "top_k": {
                "title": "Top K",
                "anyOf": [{"type": "integer"}, {"type": "null"}],
            },
        },
        "$defs": {"Filter": {"title": "Filter", "type": "object"}},
    }

    assert _without_generated_titles(schema, "concept_getArguments") == {
        "type": "object",
        "properties": {
            "concept_id": {"type": "integer"},
            "top_k": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "$defs": {"Filter": {"type": "object"}},
    }


def test_keeps_written_titles_a_property_named_title_and_values() -> None:
    schema = {
        "type": "object",
        "properties": {
            "limit": {"title": "Maximum rows", "type": "integer"},
            "title": {"title": "Title", "type": "string"},
            "filters": {"type": "object", "default": {"title": "Concept Id"}},
        },
    }

    assert _without_generated_titles(schema) == {
        "type": "object",
        "properties": {
            "limit": {"title": "Maximum rows", "type": "integer"},
            "title": {"type": "string"},
            "filters": {"type": "object", "default": {"title": "Concept Id"}},
        },
    }
