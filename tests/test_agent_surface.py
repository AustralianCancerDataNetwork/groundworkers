"""MCP schema guards and committed agent-surface fixtures.

The snapshot and budget are committed test fixtures. An intended surface change
needs ``--write``; raising a ceiling also needs a dated budget-history entry.
"""

from __future__ import annotations

import pytest

from tests.support.agent_surface import (
    BUDGET_PATH,
    REFERENCE_PATH,
    REGENERATE_COMMAND,
    budget_violation,
    diff_surfaces,
    load_json,
    reference_surface,
    surface_document,
    unbounded_numeric_params,
)
from tests.support.surface_lint import (
    allowlist_differences,
    load_allowlist,
    surface_violations,
)


@pytest.fixture(scope="module")
def surface():
    return reference_surface()


def test_agent_surface_matches_local_snapshot(surface):
    assert REFERENCE_PATH.is_file(), (
        f"Missing committed agent-surface snapshot. Regenerate it with `{REGENERATE_COMMAND}`."
    )
    differences = diff_surfaces(load_json(REFERENCE_PATH), surface)
    assert not differences, (
        "The agent-facing MCP surface changed:\n  "
        + "\n  ".join(differences)
        + f"\nIf intended, regenerate the local snapshot with `{REGENERATE_COMMAND}`."
    )


def test_agent_surface_stays_within_budget(surface):
    assert BUDGET_PATH.is_file(), (
        f"Missing committed agent-surface budget. Regenerate it with `{REGENERATE_COMMAND}`."
    )
    violation = budget_violation(surface, load_json(BUDGET_PATH))
    assert violation is None, violation


def test_reference_surface_matches_lint_allowlist(surface):
    differences = allowlist_differences(surface_violations(surface), load_allowlist())
    assert not differences, "\n".join(differences)


def test_unbounded_numeric_params_ignores_bounded_and_non_numeric():
    schema = {
        "properties": {
            "bounded": {"type": "integer", "minimum": 0, "maximum": 20},
            "lower_only": {"type": "integer", "minimum": 0},
            "upper_only": {"type": "integer", "maximum": 20},
            "open": {"type": "integer"},
            "optional_open": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "text": {"type": "string"},
        }
    }
    assert unbounded_numeric_params(schema) == [
        "lower_only",
        "open",
        "optional_open",
        "upper_only",
    ]


def test_diff_reports_added_removed_and_changed_tools():
    def tool(name, description):
        return {
            "name": name,
            "description": description,
            "inputSchema": {"properties": {}},
        }

    old = surface_document([tool("kept", "a"), tool("gone", "x")], [], [], [])
    new = surface_document([tool("kept", "changed"), tool("added", "y")], [], [], [])
    lines = diff_surfaces(old, new)
    assert "+ tool added" in lines
    assert "- tool gone" in lines
    assert any(line.startswith("~ tool kept: description") for line in lines)


def test_surface_diff_detects_changed_instructions_even_at_the_same_length():
    old = surface_document([], [], [], [], instructions="before")
    new = surface_document([], [], [], [], instructions="after!")

    assert diff_surfaces(old, new) == ["~ server instructions"]


@pytest.mark.parametrize(
    ("tool_chars", "instructions_chars", "expected"),
    [
        (100, 1050, None),
        (101, 952, "Model-visible tool surface"),
        (100, 1051, "Server instructions"),
    ],
)
def test_instruction_budget_is_separate_from_the_tool_budget(
    tool_chars, instructions_chars, expected
):
    document = {
        "summary": {
            "model_visible_tool_chars": tool_chars,
            "instructions_chars": instructions_chars,
        }
    }
    budget = {"max_model_visible_tool_chars": 100, "max_instructions_chars": 1050}
    violation = budget_violation(document, budget)
    if expected is None:
        assert violation is None
    else:
        assert violation is not None and violation.startswith(expected)


@pytest.mark.parametrize(
    "tool_name",
    (
        "concept_get",
        "concept_by_code",
        "concept_candidate_bundle",
        "concept_ground",
        "concept_search_exact",
        "concept_search_fulltext",
        "concept_search_normalized",
        "embedding_search",
        "concept_descendants",
        "concept_ancestors",
        "concept_mapping_context",
        "concept_nearest_standard_ancestor",
        "concept_navigate_to_standard",
        "concept_map_to_standard",
        "knowledge_catalogue",
        "knowledge_pack",
        "concept_extended_inheritance",
        "concept_neighbors",
        "concept_associations",
        "concept_equivalency_path",
        "concept_path",
        "system_status",
        "domain_classify",
        "embedding_encode",
        "mapping_evaluate_candidates",
        "source_plan_assisted",
        "text_decompose",
        "text_disambiguate",
        "text_mapping_cleanup",
        "text_normalize",
    ),
)
def test_mapping_workflow_tools_have_descriptions(surface, tool_name):
    tool = next(tool for tool in surface["tools"] if tool["name"] == tool_name)
    assert tool.get("description", "").strip()


@pytest.mark.parametrize(
    ("tool_name", "parameter_names"),
    [
        ("concept_get", None),
        ("concept_by_code", None),
        ("concept_candidate_bundle", None),
        ("concept_ground", None),
        ("concept_search_exact", None),
        ("concept_search_fulltext", None),
        ("concept_search_normalized", None),
        ("embedding_search", None),
        ("concept_descendants", None),
        ("concept_ancestors", None),
        ("concept_mapping_context", None),
        ("concept_nearest_standard_ancestor", None),
        ("concept_navigate_to_standard", None),
        ("concept_map_to_standard", None),
        ("knowledge_catalogue", None),
        ("knowledge_pack", None),
        ("domain_classify", ("label_values",)),
        ("embedding_encode", ()),
        (
            "mapping_evaluate_candidates",
            ("predicted_mappings", "reference_mappings", "top_k"),
        ),
        ("source_plan_assisted", ("content", "caller_hint")),
        ("text_decompose", ("domain_hint", "max_terms")),
        ("text_disambiguate", ("domain_hint", "max_interpretations")),
        ("text_mapping_cleanup", ("context",)),
        ("text_normalize", ("domain_hint",)),
    ],
)
def test_mapping_workflow_tools_document_parameters(
    surface, tool_name, parameter_names
):
    tool = next(tool for tool in surface["tools"] if tool["name"] == tool_name)
    props = tool["inputSchema"]["properties"]
    for name in props if parameter_names is None else parameter_names:
        assert props[name].get("description", "").strip(), f"{tool_name}.{name}"
