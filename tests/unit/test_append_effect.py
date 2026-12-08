import asyncio
import json
from types import SimpleNamespace
from typing import Annotated

import pytest
from mcp.types import ToolAnnotations
from oa_configurator import GenericDatabaseConfig, PackageConfigBase, RefTo, Resolver
from pydantic import Field

from groundworkers.app import Adapters, Services, _build_plugin_context
from groundworkers.base.effects import (
    AppendDestinationError,
    ToolEffectPolicy,
    append_principal,
)
from groundworkers.base.replies import AppendReply
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.plugins import PluginResourceOutOfScope, PluginTrustRequired
from groundworkers.server import _plugin_write_target
from tests.support.mcp_test_utils import create_mcp_app, mcp_request
from tests.support.stack_config import build_cdm_stack


def _test_destination(field):
    return f"store/{field}"


def _register(server, *, resolve_write_target=_test_destination):
    with server.plugin_registration(
        "fixture", resolve_write_target=resolve_write_target
    ):

        @server.tool("lookup", effect_class="read")
        def lookup():
            return {"ok": True}

        @server.tool("legacy", annotations=ToolAnnotations(readOnlyHint=True))
        def legacy():
            return {"ok": True}

        @server.tool(
            "record",
            effect_class="append",
            writes_to="records",
            result_model=AppendReply,
        )
        def record(values: Annotated[list[int], Field(max_length=100)]):
            return AppendReply(
                status="ok",
                receipt={
                    "record_id": str(sum(values)),
                    "revision": 1,
                    "supersedes": None,
                    "duplicate": False,
                    "principal_kind": append_principal.get().kind,
                },
            )


def test_read_only_policy_covers_discovery_and_direct_dispatch():
    server = GroundworkersMCPServer("effects")
    _register(server)
    assert server.list_tools() == ["lookup"]
    assert server.call("record", [1])["code"] == "POLICY_DENIED"
    assert asyncio.run(server.call_async("record", [1]))["code"] == "POLICY_DENIED"
    assert server.call("legacy")["code"] == "POLICY_DENIED"
    assert (
        "allow_undeclared_plugin_tools" in server.excluded_tool_class_reasons["legacy"]
    )
    app = create_mcp_app(server)
    assert [tool.name for tool in asyncio.run(mcp_request(app)).tools] == ["lookup"]
    denied = asyncio.run(mcp_request(app, name="record", arguments={"values": [1]}))
    assert denied.isError
    assert json.loads(denied.content[0].text)["code"] == "POLICY_DENIED"


def test_append_opt_in_principal_and_annotations():
    server = GroundworkersMCPServer(
        "effects",
        effect_policy=ToolEffectPolicy(
            allowed=frozenset({"read", "append"}),
            minimum_principal="service",
            service_principal="fixture-service",
            allow_undeclared=True,
        ),
    )
    _register(server)
    assert server.list_tools() == ["legacy", "lookup", "record"]
    assert server.describe_tools()["record"]["annotations"]["readOnlyHint"] is False
    assert "annotations" not in server.describe_tools()["legacy"]
    assert server.call("record", range(101))["code"] == "INVALID_INPUT"
    assert server.call("record", [4])["receipt"]["principal_kind"] == "service"
    assert append_principal.get().kind == "unattested"
    server.tool(
        "manual", effect_class="read", annotations=ToolAnnotations(readOnlyHint=True)
    )(lambda: {})
    with pytest.raises(ValueError, match="derived"):
        server.tool("manual", annotations=ToolAnnotations(readOnlyHint=False))(
            lambda: {}
        )
    server.disable_tool_classes(effect_classes=("append",), reason="fixture")
    assert server.call("record", [1])["code"] == "POLICY_DENIED"


def test_authenticated_principal_is_required_before_handler():
    server = GroundworkersMCPServer(
        "effects",
        effect_policy=ToolEffectPolicy(
            allowed=frozenset({"read", "append"}),
            minimum_principal="authenticated",
        ),
    )
    _register(server)
    assert server.call("record", [1])["code"] == "FORBIDDEN"


def test_invalid_write_destination_leaves_plugin_reads_available():
    def protected(_field):
        raise AppendDestinationError("The configured destination is protected.")

    server = GroundworkersMCPServer(
        "effects", effect_policy=ToolEffectPolicy(allowed=frozenset({"read", "append"}))
    )
    _register(server, resolve_write_target=protected)
    assert server.list_tools() == ["lookup"]
    assert "protected" in server.excluded_tool_class_reasons["record"]
    assert server.call("record", [1])["code"] == "POLICY_DENIED"


class FixtureConfig(PackageConfigBase):
    tool_name = "fixture"
    destination: Annotated[str, RefTo(GenericDatabaseConfig)]


def test_restricted_plugin_context_exposes_only_configured_database(tmp_path):
    stack = build_cdm_stack()
    stack.connections["fixture"] = stack.connections["cdm_main"].model_copy(
        update={"database_name": str(tmp_path / "append.db")}
    )
    stack.databases["fixture_db"] = GenericDatabaseConfig(connection="fixture")
    stack.tools["fixture"] = {"destination": "fixture_db"}
    config = build_app_config_from_stack(stack)
    writer = object()
    context = _build_plugin_context(
        config,
        Adapters(embedding_backend_factory=lambda: writer),
        Services(),
        "fixture",
    )
    with pytest.raises(PluginTrustRequired, match="cdm_engine"):
        _ = context.cdm_engine
    with pytest.raises(PluginTrustRequired, match="embedding_backend_factory"):
        _ = context.embedding_backend_factory
    with pytest.raises(PluginResourceOutOfScope, match="cdm_db"):
        context.resolver.resolve_database("cdm_db")
    assert context.resolver.resolve_database("fixture_db").name == "fixture_db"


@pytest.mark.parametrize("schema", ["cdm", "vocab", "vectors", "review"])
def test_write_target_checks_physical_host_schemas(schema):
    stack = build_cdm_stack(cdm_schema="cdm", vocab_schema="vocab")
    stack.connections["alias"] = stack.connections["cdm_main"].model_copy(
        update={"user": "fixture"}
    )
    stack.databases["fixture_db"] = GenericDatabaseConfig(
        connection="alias", schema_name=schema
    )
    stack.databases["vectors"] = GenericDatabaseConfig(
        connection="cdm_main", schema_name="vectors"
    )
    stack.tools["fixture"] = {"destination": "fixture_db"}
    resolver = Resolver(stack)
    config = SimpleNamespace(
        stack=stack,
        cdm_database=resolver.resolve_database("cdm_db"),
        vector_store=SimpleNamespace(database=resolver.resolve_database("vectors")),
    )
    plugin_config = FixtureConfig.validate_candidate(stack)
    if schema == "review":
        assert (
            _plugin_write_target(config, plugin_config, "destination")
            == "fixture_db/review"
        )
    else:
        with pytest.raises(ValueError, match="protected host destination"):
            _plugin_write_target(config, plugin_config, "destination")
