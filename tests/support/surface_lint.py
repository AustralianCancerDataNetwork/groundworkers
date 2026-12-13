"""Check the reference MCP tool surface with `python -m tests.support.surface_lint`."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Iterator
from typing import Any

from groundworkers.toolsets import Toolset
from tests.support.agent_surface import (
    SURFACE_DIR,
    has_typed_output_schema,
    reference_surface,
    unbounded_numeric_params,
)

type Violation = tuple[str, str, str | None]

ALLOWLIST_PATH = SURFACE_DIR / "surface_lint_allowlist.json"
RULE_FIXES = {
    "annotations": "Declare MCP tool annotations.",
    "bounded-numeric": "Declare both a lower and an upper schema bound.",
    "canonical-default": (
        "Set active_only to true or standard_only to false. For limit, use 25 for "
        "search or embedding tools and 50 for other graph tools."
    ),
    "canonical-name": "Use domain_id or vocabulary_id in place of the old name.",
    "closed-set-enum": "Declare an enum or const for the allowed strings.",
    "model-name": "Remove model_name from the tool input schema.",
    "output-schema": "Declare an output schema that names the reply fields.",
}
_CLOSED_SET_PARAMS = frozenset(
    {
        "content_encoding",
        "direction",
        "domain",
        # Singular domain_id and vocabulary_id values come from the loaded database.
        "domain_ids",
        "domains",
        "layer",
        "match_mode",
        "normalization_profile",
        "predicate_kinds",
        "tier_policy",
    }
)


def _annotations_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    if not tool.get("annotations"):
        yield "annotations", tool["name"], None


def _output_schema_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    if not has_typed_output_schema(tool):
        yield "output-schema", tool["name"], None


def _bounded_numeric_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    for parameter in unbounded_numeric_params(tool.get("inputSchema") or {}):
        yield "bounded-numeric", tool["name"], parameter


def _canonical_name_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    props = (tool.get("inputSchema") or {}).get("properties", {})
    for parameter in ("domain", "vocabulary"):
        if parameter in props:
            yield "canonical-name", tool["name"], parameter


def _model_name_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    if "model_name" in (tool.get("inputSchema") or {}).get("properties", {}):
        yield "model-name", tool["name"], "model_name"


def _string_schemas(
    schema: dict[str, Any],
    definitions: dict[str, Any],
    seen: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    """Find string branches, including array items and Pydantic definitions."""
    if schema.get("type") == "string":
        yield schema
        return
    if ref := schema.get("$ref"):
        name = ref.removeprefix("#/$defs/")
        if ref.startswith("#/$defs/") and name in definitions and ref not in seen:
            yield from _string_schemas(definitions[name], definitions, seen | {ref})
    for branch in schema.get("anyOf", schema.get("oneOf", ())):
        yield from _string_schemas(branch, definitions, seen)
    if isinstance(items := schema.get("items"), dict):
        yield from _string_schemas(items, definitions, seen)


def _closed_set_violations(tool: dict[str, Any]) -> Iterator[Violation]:
    schema = tool.get("inputSchema") or {}
    for parameter, prop in schema.get("properties", {}).items():
        if parameter in _CLOSED_SET_PARAMS and any(
            not branch.get("enum") and "const" not in branch
            for branch in _string_schemas(prop, schema.get("$defs", {}))
        ):
            yield "closed-set-enum", tool["name"], parameter


def _default_violations(
    tool: dict[str, Any], toolsets: Collection[str]
) -> Iterator[Violation]:
    props = (tool.get("inputSchema") or {}).get("properties", {})
    for name, expected in (("active_only", True), ("standard_only", False)):
        if name in props and props[name].get("default") is not expected:
            yield "canonical-default", tool["name"], name
    if "limit" not in props:
        return
    if Toolset.SEARCH in toolsets or Toolset.EMBEDDING in toolsets:
        limit = 25
    elif Toolset.GRAPH in toolsets:
        limit = 50
    else:
        return
    if props["limit"].get("default") != limit:
        yield "canonical-default", tool["name"], "limit"


def lint_tool(tool: dict[str, Any], toolsets: Collection[str] = ()) -> set[Violation]:
    """Check one advertised tool with its server-declared toolsets."""
    return {
        *_annotations_violations(tool),
        *_output_schema_violations(tool),
        *_bounded_numeric_violations(tool),
        *_closed_set_violations(tool),
        *_canonical_name_violations(tool),
        *_default_violations(tool, toolsets),
        *_model_name_violations(tool),
    }


def surface_violations(surface: dict[str, Any]) -> set[Violation]:
    return {
        violation
        for tool in surface["tools"]
        for violation in lint_tool(tool, surface["toolsets"][tool["name"]])
    }


def _violation_key(violation: Violation) -> tuple[str, str, str]:
    rule, tool, parameter = violation
    return rule, tool, parameter or ""


def load_allowlist() -> set[Violation]:
    entries = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    keys = [(entry["rule"], entry["tool"], entry["parameter"]) for entry in entries]
    if keys != sorted(set(keys), key=_violation_key):
        raise ValueError("Surface lint allowlist entries must be sorted and unique.")
    if any(not entry["reason"].strip() for entry in entries):
        raise ValueError("Each surface lint allowlist entry needs a reason.")
    return set(keys)


def _tool_location(tool: str, parameter: str | None) -> str:
    return tool if parameter is None else f"{tool}.{parameter}"


def allowlist_differences(actual: set[Violation], allowed: set[Violation]) -> list[str]:
    messages = [
        f"[{rule}] {_tool_location(tool, param)}: {RULE_FIXES[rule]}"
        for rule, tool, param in sorted(actual - allowed, key=_violation_key)
    ]
    messages.extend(
        f"[{rule}] {_tool_location(tool, param)}: delete the stale allowlist entry."
        for rule, tool, param in sorted(allowed - actual, key=_violation_key)
    )
    return messages


def main() -> int:
    logging.getLogger("mcp").setLevel(logging.WARNING)
    actual = surface_violations(reference_surface())
    allowed = load_allowlist()
    ordered = sorted(actual, key=_violation_key)
    for rule in RULE_FIXES:
        locations = [_tool_location(tool, p) for r, tool, p in ordered if r == rule]
        count = sum(r == rule for r, _, _ in allowed)
        print(f"{rule}: {len(locations)} ({count} allowlisted)")
        for location in locations:
            print(f"  {location}")
    differences = allowlist_differences(actual, allowed)
    for message in differences:
        print(message)
    return int(bool(differences))


if __name__ == "__main__":
    raise SystemExit(main())
