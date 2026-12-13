"""The domain classifier's published outputs, and every copy that must match them."""

from __future__ import annotations

import ast
import re
from importlib.resources import files

import yaml

from groundworkers.services import domain as domain_service
from groundworkers.services.domain import (
    CLASSIFIABLE_DOMAINS,
    DOMAIN_CLASSIFY_OUTPUTS,
    NON_CLINICAL,
)

ROUTING_PACK = (
    files("groundworkers") / "knowledge" / "packs" / "core" / "domain-routing"
)


def _routed_domains() -> set[str]:
    rules = yaml.safe_load((ROUTING_PACK / "rules.yaml").read_text(encoding="utf-8"))
    return set(rules["domain_to_table"])


def test_clinical_outputs_are_routed_domains() -> None:
    assert set(CLASSIFIABLE_DOMAINS) <= _routed_domains()


def test_non_clinical_labels_are_not_routed_domains() -> None:
    assert not set(NON_CLINICAL) & _routed_domains()


def test_response_schema_allows_exactly_the_published_outputs() -> None:
    schema_enum = domain_service._DOMAIN_RESPONSE_SCHEMA["additionalProperties"][
        "oneOf"
    ][0]["enum"]
    assert set(schema_enum) == DOMAIN_CLASSIFY_OUTPUTS


def test_tool_description_names_every_published_output() -> None:
    source = (
        files("groundworkers.tools")
        .joinpath("domain_tools.py")
        .read_text(encoding="utf-8")
    )
    tool = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "domain_classify"
    )
    description = ast.get_docstring(tool)
    assert description is not None
    names = {
        name
        for name in DOMAIN_CLASSIFY_OUTPUTS
        if re.search(rf"\b{re.escape(name)}\b", description)
    }

    assert names == DOMAIN_CLASSIFY_OUTPUTS
