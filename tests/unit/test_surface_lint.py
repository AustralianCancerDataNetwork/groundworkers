import pytest

from tests.support.surface_lint import allowlist_differences, lint_tool


@pytest.fixture
def tool():
    return {
        "name": "probe",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {"properties": {}},
        "outputSchema": {"properties": {"data": {"type": "object"}}},
    }


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("annotations", {"readOnlyHint": True}, set()),
        ("annotations", None, {("annotations", "probe", None)}),
        ("outputSchema", {"properties": {"value": {"type": "string"}}}, set()),
        ("outputSchema", {"type": "object"}, {("output-schema", "probe", None)}),
    ],
)
def test_tool_contract_fields(tool, field, value, expected):
    tool[field] = value
    assert lint_tool(tool) == expected


@pytest.mark.parametrize(
    ("parameter", "schema", "rules"),
    [
        ("depth", {"type": "integer", "minimum": 1, "maximum": 20}, ()),
        ("depth", {"type": "integer", "minimum": 1}, ("bounded-numeric",)),
        ("depth", {"type": "number", "exclusiveMaximum": 20}, ("bounded-numeric",)),
        ("domain_id", {"type": "string", "enum": ["Drug", "Condition"]}, ()),
        ("domain", {"type": "string", "const": "Drug"}, ("canonical-name",)),
        ("vocabulary", {"type": "string"}, ("canonical-name",)),
        ("vocabulary_ids", {"type": "array", "items": {"type": "string"}}, ()),
        ("query", {"type": "string"}, ()),
        ("model_name", {"type": "string"}, ("model-name",)),
        ("direction", {"type": "string"}, ("closed-set-enum",)),
        ("direction", {"type": "string", "const": "out"}, ()),
        (
            "predicate_kinds",
            {"type": "array", "items": {"type": "string", "enum": ["Hierarchy"]}},
            (),
        ),
        (
            "predicate_kinds",
            {
                "anyOf": [
                    {"type": "array", "items": {"type": "string"}},
                    {"type": "null"},
                ]
            },
            ("closed-set-enum",),
        ),
        ("normalization_profile", {"$ref": "#/$defs/Profile"}, ()),
        ("active_only", {"type": "boolean", "default": True}, ()),
        ("active_only", {"type": "boolean", "default": False}, ("canonical-default",)),
        ("active_only", {"type": "boolean", "default": 1}, ("canonical-default",)),
        ("standard_only", {"type": "boolean", "default": False}, ()),
        ("standard_only", {"type": "boolean", "default": True}, ("canonical-default",)),
        ("standard_only", {"type": "boolean"}, ("canonical-default",)),
    ],
)
def test_parameter_rules(tool, parameter, schema, rules):
    tool["inputSchema"] = {
        "properties": {parameter: schema},
        "$defs": {"Profile": {"type": "string", "enum": ["verbatim", "aggressive"]}},
    }
    assert lint_tool(tool) == {(rule, "probe", parameter) for rule in rules}


@pytest.mark.parametrize(
    ("toolsets", "default", "expected"),
    [
        (("search",), 25, set()),
        (("search",), 50, {("canonical-default", "probe", "limit")}),
        (("embedding",), 25, set()),
        (("embedding",), 10, {("canonical-default", "probe", "limit")}),
        (("graph",), 50, set()),
        (("graph",), 25, {("canonical-default", "probe", "limit")}),
        (("graph", "search"), 25, set()),
        (("graph", "embedding"), 50, {("canonical-default", "probe", "limit")}),
        (("mapping",), 10, set()),
    ],
)
def test_limit_default_uses_server_toolsets(tool, toolsets, default, expected):
    tool["inputSchema"]["properties"]["limit"] = {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
        "default": default,
    }
    assert lint_tool(tool, toolsets) == expected


def test_allowlist_diagnostics_describe_new_and_stale_entries():
    actual = {("canonical-name", "probe", "domain")}
    allowed = {("output-schema", "probe", None)}
    assert allowlist_differences(actual, allowed) == [
        "[canonical-name] probe.domain: Use domain_id or vocabulary_id in place of the old name.",
        "[output-schema] probe: delete the stale allowlist entry.",
    ]
