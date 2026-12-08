import asyncio
import inspect
import json
import os
import subprocess
import sys
import threading
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from groundworkers.adapters.llm import LLMAdapter
from groundworkers.app import build_adapters, build_application
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.server import GroundworkersMCPServer, PromptArgument
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.server import create_server, main, parse_args, run_rest_api
from groundworkers.services.text import TextService
from groundworkers.tools.text_tools import register_text_tools
from tests.support.stack_config import (
    add_chat_model,
    build_cdm_stack,
    build_embedding_stack,
)


def _stack_without_backends():
    return build_cdm_stack()


def _stack_with_cdm():
    return build_cdm_stack()


def test_cdm_only_stack_serves_graph_tools_without_embedding_tools():
    """A CDM-only stack gets vocabulary, graph, and lexical grounding.

    Graph availability follows the resolved CDM database. It is not gated on an
    [tools.omop_graph] section: omop-graph 2.x made that config internal, so
    requiring it left a valid CDM stack with no graph tools at all.
    """
    config = build_app_config_from_stack(_stack_without_backends())
    server = create_server(config)
    names = server.list_tools()
    assert "concept_search_exact" in names
    assert "concept_get" in names
    assert "concept_ground" in names
    # Embedding tools still require a vector store and model.
    assert "embedding_index_status" not in names
    assert "config://active" in server.list_resources()


def test_server_registers_concept_tools_for_a_resolved_cdm_database():
    config = build_app_config_from_stack(_stack_with_cdm())
    server = create_server(config)
    names = server.list_tools()
    assert "concept_get" in names
    assert "concept_by_code" in names
    assert "concept_ancestors" in names
    assert "concept_shared_standard_ancestor" in names
    assert "concept_descendants" in names


def test_direct_model_calls_reuse_the_server_loop():
    loops = []

    async def complete(messages, **kwargs):
        loops.append(asyncio.get_running_loop())
        content = '{"normalized": "diabetes", "original": "dm", "confidence": "high"}'
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    backend = SimpleNamespace(model="test-model", async_complete=complete)
    server = GroundworkersMCPServer("groundworkers-test")
    register_text_tools(
        server, TextService(LLMAdapter(backend_factory=lambda: backend))
    )

    first = server.call("text_normalize", text="dm")
    second = server.call("text_normalize", text="dm")
    assert first["normalized"] == "diabetes"
    assert first == second
    assert len(loops) == 2 and loops[0] is loops[1]


def test_every_reference_server_tool_has_read_only_annotations():
    from tests.support.agent_surface import reference_server

    with reference_server() as server:
        tools = server.describe_tools()

    assert tools
    assert all(tool["annotations"]["readOnlyHint"] is True for tool in tools.values())


def test_server_registers_embedding_tools_when_enabled(tmp_path: Path):
    stack = build_embedding_stack()
    stack.connections["embedding_main"].database_name = str(tmp_path / "omop_emb.db")
    config = build_app_config_from_stack(stack)
    server = create_server(config)
    names = server.list_tools()
    assert "embedding_index_status" in names
    assert "embedding_neighbours" in names


def test_build_adapters_leaves_only_embedding_components_unset():
    config = build_app_config_from_stack(_stack_without_backends())
    adapters = build_adapters(config)
    assert adapters.cdm is not None
    # Graph follows the CDM database; embedding needs a vector store and model.
    assert adapters.omop_graph is not None
    assert adapters.omop_graph.embedding_resolver_active is False
    assert adapters.omop_emb is None


def test_build_application_exposes_services_container():
    config = build_app_config_from_stack(_stack_without_backends())
    app = build_application(config)
    assert app.adapters.omop_graph is not None
    assert app.services.graph is not None
    assert app.services.grounding is not None
    assert app.services.mapping is not None
    assert app.services.source_planning is not None


def test_runtime_config_masks_api_keys(tmp_path: Path):
    stack = build_embedding_stack()
    add_chat_model(stack, api_key="chat-secret")
    stack.providers["embedding_provider"].api_key = "emb-secret"
    stack.connections["embedding_main"].database_name = str(tmp_path / "omop_emb.db")
    config = build_app_config_from_stack(stack)

    described = config.describe()

    # Chat and embedding models are the same kind of entry and redact identically.
    assert described["model"]["provider"]["api_key_configured"] is True
    assert described["llm_model"]["provider"]["api_key_configured"] is True
    assert "chat-secret" not in repr(described)
    assert "emb-secret" not in repr(described)


def test_embedding_store_is_resolved_lazily_and_shared(monkeypatch, tmp_path: Path):
    stack = build_embedding_stack()
    stack.connections["embedding_main"].database_name = str(tmp_path / "emb.db")
    config = build_app_config_from_stack(stack)
    backend = object()
    calls: list[object] = []

    def resolve(resolved_store):
        calls.append(resolved_store)
        return backend

    monkeypatch.setattr("omop_emb.backends.open_vector_store_reader", resolve)

    adapters = build_adapters(config)

    assert calls == []
    assert adapters.omop_emb is not None
    assert adapters.omop_emb._get_backend() is backend
    assert adapters.omop_emb._get_backend() is backend
    assert calls == [config.vector_store]


@pytest.mark.parametrize("backend_name", ["store", "embedding", "chat", "graph"])
def test_lazy_backends_build_once_across_threads(
    backend_name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from groundworkers.adapters.omop_graph import OmopGraphAdapter

    stack = build_embedding_stack()
    stack.connections["embedding_main"].database_name = str(tmp_path / "emb.db")
    add_chat_model(stack)
    config = build_app_config_from_stack(stack)
    count = 0
    count_lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()
    callers = threading.Barrier(8)
    backend = object()

    def build(*_args: Any) -> object:
        nonlocal count
        with count_lock:
            count += 1
        started.set()
        assert release.wait(timeout=5)
        return backend

    monkeypatch.setattr("omop_emb.backends.open_vector_store_reader", build)
    monkeypatch.setattr("omop_llm.build_model_backend_from_resolved", build)
    monkeypatch.setattr(OmopGraphAdapter, "_build_kg", build)
    adapters = build_adapters(config)
    assert adapters.omop_graph is not None
    getter = {
        "store": adapters.embedding_backend_factory,
        "embedding": adapters.embedding_model_backend_factory,
        "chat": adapters.chat_backend_factory,
        "graph": adapters.omop_graph._get_kg,
    }[backend_name]
    assert getter is not None

    def invoke() -> object:
        callers.wait(timeout=5)
        return getter()

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(invoke) for _ in range(8)]
            try:
                assert started.wait(timeout=5)
            finally:
                release.set()
            assert all(future.result(timeout=5) is backend for future in futures)
        assert count == 1
    finally:
        config.cdm_engine.dispose()


def test_streamable_http_transport_runs_in_stateless_json_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict[str, object] = {}

    class FakeFastMCP:
        def __init__(self, name: str, **kwargs):
            captured["name"] = name
            captured["kwargs"] = kwargs

        def tool(self, name=None, description=None):
            return lambda func: func

        def prompt(self, name=None, description=None):
            return lambda func: func

        def resource(self, uri, description=None):
            return lambda func: func

        def run(self, transport: str):
            captured["transport"] = transport

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP", FakeFastMCP)

    server = GroundworkersMCPServer("groundworkers-test")
    server.run(transport="streamable-http", host="0.0.0.0", port=18080)

    assert captured["name"] == "groundworkers-test"
    assert captured["transport"] == "streamable-http"
    assert captured["kwargs"] == {
        "host": "0.0.0.0",
        "port": 18080,
        "json_response": True,
        "stateless_http": True,
        "instructions": None,
    }


def test_stdio_transport_runs_without_json_responses(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    class FakeFastMCP:
        def __init__(self, name: str, **kwargs):
            captured["name"] = name
            captured["kwargs"] = kwargs

        def tool(self, name=None, description=None):
            return lambda func: func

        def prompt(self, name=None, description=None):
            return lambda func: func

        def resource(self, uri, description=None):
            return lambda func: func

        def run(self, transport: str):
            captured["transport"] = transport

    monkeypatch.setattr("mcp.server.fastmcp.FastMCP", FakeFastMCP)

    server = GroundworkersMCPServer("groundworkers-test")
    server.run(transport="stdio", host="127.0.0.1", port=18080)

    assert captured["name"] == "groundworkers-test"
    assert captured["transport"] == "stdio"
    assert captured["kwargs"] == {
        "host": "127.0.0.1",
        "port": 18080,
        "json_response": False,
        "stateless_http": True,
        "instructions": None,
    }


def test_fastmcp_preserves_native_async_tool_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model-facing tools stay on one persistent transport event loop."""

    from mcp.server.fastmcp import FastMCP

    captured: dict[str, Any] = {}
    invocation_loops: list[asyncio.AbstractEventLoop] = []
    caller_thread = threading.get_ident()

    server = GroundworkersMCPServer("groundworkers-test")

    @server.tool("embedding_encode")
    async def embedding_encode(
        text: str, model_name: str | None = None
    ) -> dict[str, Any]:
        invocation_loops.append(asyncio.get_running_loop())
        assert threading.get_ident() == caller_thread
        return {"text": text, "model_name": model_name}

    @server.tool("backend_failure")
    async def backend_failure() -> dict[str, Any]:
        raise GroundworkersError("BACKEND_UNAVAIL", "provider unavailable")

    def capture_run(app: FastMCP, transport: str) -> None:
        captured["app"] = app
        captured["transport"] = transport

    monkeypatch.setattr(FastMCP, "run", capture_run)
    server.run(transport="stdio")

    app = captured["app"]
    assert isinstance(app, FastMCP)
    registered = app._tool_manager.get_tool("embedding_encode")
    assert registered is not None
    assert registered.is_async is True
    assert inspect.signature(registered.fn) == inspect.signature(embedding_encode)

    async def invoke() -> tuple[Any, Any, Any]:
        first_result = await app.call_tool(
            "embedding_encode",
            {"text": "first", "model_name": "configured-model"},
        )
        second_result = await app.call_tool(
            "embedding_encode",
            {"text": "second", "model_name": "configured-model"},
        )
        failure_result = await app.call_tool("backend_failure", {})
        return first_result, second_result, failure_result

    first, second, failure = asyncio.run(invoke())

    assert len(invocation_loops) == 2
    assert invocation_loops[0] is invocation_loops[1]
    _content, structured = first
    assert structured == {
        "text": "first",
        "model_name": "configured-model",
    }
    _content, structured = second
    assert structured["text"] == "second"
    assert failure.isError is True
    assert failure.structuredContent is None
    failure_body = json.loads(failure.content[0].text)
    assert failure_body == {
        "error": True,
        "code": "BACKEND_UNAVAIL",
        "message": "provider unavailable",
        "retryable": True,
    }


def test_fastmcp_sync_tool_does_not_block_other_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.fastmcp import FastMCP

    captured: list[FastMCP] = []
    monkeypatch.setattr(FastMCP, "run", lambda app, **_: captured.append(app))
    server = GroundworkersMCPServer("concurrent-tools")
    release = threading.Event()
    finished = threading.Event()
    binding = ContextVar("request_binding", default="missing")

    async def invoke() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        @server.tool()
        def slow() -> dict[str, bool]:
            loop.call_soon_threadsafe(started.set)
            released = release.wait(timeout=3)
            finished.set()
            return {"released": released}

        @server.tool()
        def fast() -> dict[str, str | bool]:
            request = captured[0]._mcp_server.request_context
            return {
                "slow_finished": finished.is_set(),
                "binding": binding.get(),
                "has_mcp_request": request.request_id is not None,
            }

        server.run()
        async with create_connected_server_and_client_session(
            captured[0]._mcp_server
        ) as session:
            slow_call = asyncio.create_task(session.call_tool("slow", {}))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                result = await asyncio.wait_for(
                    session.call_tool("fast", {}), timeout=5
                )
                assert result.structuredContent == {
                    "slow_finished": False,
                    "binding": "transport-context",
                    "has_mcp_request": True,
                }
            finally:
                release.set()
                slow_result = await asyncio.wait_for(slow_call, timeout=5)
            assert slow_result.structuredContent == {"released": True}

    token = binding.set("transport-context")
    try:
        asyncio.run(invoke())
    finally:
        binding.reset(token)


@pytest.mark.parametrize(
    ("sqlstate", "expected_code"),
    [("57014", "QUERY_TIMEOUT"), ("23505", "INTERNAL_ERROR")],
)
def test_fastmcp_maps_only_query_cancellation(
    monkeypatch: pytest.MonkeyPatch, sqlstate: str, expected_code: str
) -> None:
    from mcp.server.fastmcp import FastMCP
    from sqlalchemy.exc import DBAPIError

    captured: list[FastMCP] = []
    monkeypatch.setattr(FastMCP, "run", lambda app, **_: captured.append(app))
    server = GroundworkersMCPServer("timeout-mapping")

    class DriverError(Exception):
        pass

    @server.tool()
    def failing_query() -> dict[str, Any]:
        original = DriverError("database detail")
        original.sqlstate = sqlstate
        try:
            raise DBAPIError(None, None, original)
        except DBAPIError as exc:
            raise RuntimeError("query failed") from exc

    server.run()
    result = asyncio.run(captured[0].call_tool("failing_query", {}))
    assert result.isError is True
    assert result.structuredContent is None
    body = json.loads(result.content[0].text)
    assert body["code"] == expected_code
    if expected_code == "QUERY_TIMEOUT":
        assert "Narrow the request" in body["message"]


def test_mcp_transport_rejects_undeclared_arguments_for_builtin_and_plugin_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.fastmcp import FastMCP

    captured: dict[str, Any] = {}
    server = GroundworkersMCPServer("groundworkers-test")

    @server.tool("sync_lookup")
    def sync_lookup(
        concept_id: int, vocabulary_id: str | None = None
    ) -> dict[str, Any]:
        return {"concept_id": concept_id, "vocabulary_id": vocabulary_id}

    @server.tool("async_lookup")
    async def async_lookup(query: str) -> dict[str, str]:
        return {"query": query}

    with server.plugin_registration("argument-check"):

        @server.tool("plugin_lookup", effect_class="read")
        def plugin_lookup(code: str) -> dict[str, str]:
            return {"code": code}

    def capture_run(app: FastMCP, transport: str) -> None:
        captured["app"] = app

    monkeypatch.setattr(FastMCP, "run", capture_run)
    server.run(transport="stdio")

    async def invoke() -> list[dict[str, Any]]:
        async with create_connected_server_and_client_session(
            captured["app"]
        ) as client:
            sync_error = await client.call_tool(
                "sync_lookup",
                {"concept_id": 1, "vocabulary_idd": "SNOMED"},
            )
            multiple_errors = await client.call_tool(
                "sync_lookup",
                {
                    "concept_id": 1,
                    "vocabulary_idd": "SNOMED",
                    "concept_idx": 2,
                },
            )
            async_error = await client.call_tool(
                "async_lookup", {"query": "demo", "unexpected": True}
            )
            plugin_error = await client.call_tool(
                "plugin_lookup", {"code": "C1", "extra": "value"}
            )
            sync_result = await client.call_tool(
                "sync_lookup", {"concept_id": 1, "vocabulary_id": "SNOMED"}
            )
            async_result = await client.call_tool("async_lookup", {"query": "demo"})
            results = (
                sync_error,
                multiple_errors,
                async_error,
                plugin_error,
                sync_result,
                async_result,
            )
            assert all(result.isError for result in results[:4])
            assert all(not result.isError for result in results[4:])
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools["sync_lookup"].inputSchema["properties"]) == {
                "concept_id",
                "vocabulary_id",
            }
            assert (
                tools["sync_lookup"].inputSchema.get("additionalProperties")
                is not False
            )
            return [
                result.structuredContent or json.loads(result.content[0].text)
                for result in results
            ]

    (
        sync_error,
        multiple_errors,
        async_error,
        plugin_error,
        sync_result,
        async_result,
    ) = asyncio.run(invoke())

    assert sync_error["code"] == "INVALID_INPUT"
    assert "vocabulary_idd" in sync_error["message"]
    assert "vocabulary_id" in sync_error["message"]
    assert multiple_errors["code"] == "INVALID_INPUT"
    assert "vocabulary_idd" in multiple_errors["message"]
    assert "concept_idx" in multiple_errors["message"]
    assert async_error["code"] == "INVALID_INPUT"
    assert "unexpected" in async_error["message"]
    assert plugin_error["code"] == "INVALID_INPUT"
    assert "extra" in plugin_error["message"]
    assert sync_result == {"concept_id": 1, "vocabulary_id": "SNOMED"}
    assert async_result == {"query": "demo"}


def test_mcp_transport_validates_argument_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.fastmcp import FastMCP

    captured: dict[str, FastMCP] = {}
    server = GroundworkersMCPServer("groundworkers-test")

    @server.tool("schema_lookup")
    def schema_lookup(schema: str) -> dict[str, str]:
        return {"received": schema}

    def capture_run(app: FastMCP, transport: str) -> None:
        captured["app"] = app

    monkeypatch.setattr(FastMCP, "run", capture_run)
    server.run(transport="stdio")

    async def invoke() -> None:
        async with create_connected_server_and_client_session(
            captured["app"]
        ) as client:
            (tool,) = (await client.list_tools()).tools
            assert set(tool.inputSchema["properties"]) == {"schema"}

            result = await client.call_tool("schema_lookup", {"schema": "study"})
            assert not result.isError
            assert result.structuredContent == {"received": "study"}

            for argument in ("schem", "field_schema"):
                result = await client.call_tool("schema_lookup", {argument: "study"})
                assert result.isError
                error = json.loads(result.content[0].text)
                assert error["code"] == "INVALID_INPUT"
                assert error["message"] == (
                    f"Undeclared tool argument(s): {argument} (did you mean 'schema'?)"
                )

    asyncio.run(invoke())


def test_fastmcp_preserves_explicit_prompt_metadata_and_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mcp.server.fastmcp import FastMCP

    captured: dict[str, Any] = {}
    server = GroundworkersMCPServer("groundworkers-test")

    @server.prompt(
        "structure_question",
        title="Structure a research question",
        description="Start a structured research-question workflow.",
        arguments=[
            PromptArgument(
                "question",
                "The research question to structure.",
                required=True,
            )
        ],
    )
    def structure_question(**arguments: str) -> str:
        return arguments["question"]

    def capture_run(app: FastMCP, transport: str) -> None:
        captured["app"] = app
        captured["transport"] = transport

    monkeypatch.setattr(FastMCP, "run", capture_run)
    server.run(transport="stdio")

    app = captured["app"]
    assert isinstance(app, FastMCP)
    prompt = app._prompt_manager.get_prompt("structure_question")
    assert prompt is not None
    assert prompt.title == "Structure a research question"
    assert prompt.description == "Start a structured research-question workflow."
    assert prompt.arguments is not None
    assert [argument.model_dump() for argument in prompt.arguments] == [
        {
            "name": "question",
            "description": "The research question to structure.",
            "required": True,
        }
    ]
    rendered = asyncio.run(prompt.render({"question": "Does treatment work?"}))
    assert rendered[0].content.text == "Does treatment work?"

    with pytest.raises(ValueError, match="Missing required prompt arguments"):
        server.call_prompt("structure_question")
    with pytest.raises(ValueError, match="Unknown prompt arguments"):
        server.call_prompt(
            "structure_question",
            question="Does treatment work?",
            unexpected="value",
        )


def test_parse_args_accepts_rest_transport() -> None:
    args = parse_args(["--transport", "rest", "--port", "8088"])

    assert args.transport == "rest"
    assert args.port == 8088


def test_main_uses_configured_mcp_defaults_when_no_overrides_are_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = build_app_config_from_stack(
        build_cdm_stack(
            groundworkers={
                "mcp_transport": "stdio",
                "mcp_host": "0.0.0.0",
                "mcp_port": 18888,
            }
        )
    )
    fake_application = object()
    captured: dict[str, object] = {}

    class FakeServer:
        def run(self, *, transport: str, host: str, port: int) -> None:
            captured["run"] = {
                "transport": transport,
                "host": host,
                "port": port,
            }

    def fake_build_app_config(*, config_path=None):
        captured["build_app_config"] = {"config_path": config_path}
        return config

    monkeypatch.setattr("groundworkers.server.build_app_config", fake_build_app_config)
    monkeypatch.setattr(
        "groundworkers.server.build_application", lambda _: fake_application
    )
    monkeypatch.setattr(
        "groundworkers.server.create_server", lambda *_args, **_kwargs: FakeServer()
    )

    main([])

    assert captured["build_app_config"] == {"config_path": None}
    assert captured["run"] == {
        "transport": "stdio",
        "host": "0.0.0.0",
        "port": 18888,
    }


def test_main_routes_rest_startup_to_rest_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = build_app_config_from_stack(
        build_cdm_stack(
            groundworkers={
                "mcp_transport": "streamable-http",
                "mcp_host": "127.0.0.1",
                "mcp_port": 18080,
                "rest_host": "127.0.0.1",
                "rest_port": 18181,
                "rest_base_path": "/v1",
            }
        )
    )
    fake_application = object()
    captured: dict[str, object] = {}

    class FakeServer:
        def run(self, *, transport: str, host: str, port: int) -> None:
            captured["run"] = {
                "transport": transport,
                "host": host,
                "port": port,
            }

    def fake_build_app_config(*, config_path=None):
        captured["build_app_config"] = {"config_path": config_path}
        return config

    def fake_run_rest_api(app_config, application, *, host: str, port: int) -> None:
        captured["rest"] = {
            "config": app_config,
            "application": application,
            "host": host,
            "port": port,
        }

    monkeypatch.setattr("groundworkers.server.build_app_config", fake_build_app_config)
    monkeypatch.setattr(
        "groundworkers.server.build_application", lambda _: fake_application
    )
    monkeypatch.setattr(
        "groundworkers.server.create_server", lambda *_args, **_kwargs: FakeServer()
    )
    monkeypatch.setattr("groundworkers.server.run_rest_api", fake_run_rest_api)

    main(["--transport", "rest", "--host", "0.0.0.0", "--port", "19090"])

    assert captured["build_app_config"] == {"config_path": None}
    assert captured["rest"] == {
        "config": config,
        "application": fake_application,
        "host": "0.0.0.0",
        "port": 19090,
    }
    assert "run" not in captured


def test_main_launches_setup_tui_without_building_runtime_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_build_app_config(*, config_path=None):
        raise AssertionError("setup TUI should handle config loading itself")

    def fake_launch_tui(*, config_path=None) -> None:
        captured["launch"] = {"config_path": config_path}

    monkeypatch.setattr("groundworkers.server.build_app_config", fake_build_app_config)
    monkeypatch.setattr(
        "groundworkers.server._launch_groundworkers_tui", fake_launch_tui
    )

    main(["--tui", "--config-path", "/tmp/stack.toml"])

    assert captured["launch"] == {"config_path": "/tmp/stack.toml"}


def test_main_launches_setup_tui_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_launch_tui(*, config_path=None) -> None:
        captured["launch"] = {"config_path": config_path}

    monkeypatch.setattr(
        "groundworkers.server._launch_groundworkers_tui", fake_launch_tui
    )

    main(["tui"])

    assert captured["launch"] == {"config_path": None}


def test_run_rest_api_uses_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    config = build_app_config_from_stack(_stack_without_backends())
    app = build_application(config)
    captured: dict[str, object] = {}

    def fake_create_rest_app(application, *, base_path: str):
        captured["application"] = application
        captured["base_path"] = base_path
        return object()

    def fake_uvicorn_run(api, *, host: str, port: int):
        captured["api"] = api
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setattr("groundworkers.server.create_rest_app", fake_create_rest_app)
    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    run_rest_api(config, app, host="0.0.0.0", port=18181)

    assert os.environ["PGCONNECT_TIMEOUT"] == "20"
    assert captured["application"] is app
    assert captured["base_path"] == config.groundworkers.rest_base_path
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 18181


def test_verbosity_flag_is_counted() -> None:
    assert parse_args([]).verbose == 0
    assert parse_args(["-vv"]).verbose == 2


def test_logging_is_configured_before_the_stack_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordering matters: oa-configurator warns during load.

    Its loose-file-permissions warning is emitted while reading config.toml, so
    configuring logging afterwards would let it fall through to Python's bare
    last-resort handler, unformatted.
    """
    configured: list[int] = []

    def fake_configure_logging(config=None, *, verbosity=0, **_):
        configured.append(verbosity)

    def fail_to_load(*, config_path=None):
        raise FileNotFoundError("config missing")

    monkeypatch.setattr(
        "groundworkers.config.GroundworkersConfig.configure_logging",
        classmethod(
            lambda cls, config=None, *, verbosity=0, **kw: configured.append(verbosity)
        ),
    )
    monkeypatch.setattr("groundworkers.server.build_app_config", fail_to_load)

    with pytest.raises(SystemExit, match="groundworkers tui"):
        main(["-vv"])

    assert configured == [2]


@pytest.mark.parametrize("existing, expected", [(None, "20"), ("4", "4")])
def test_main_sets_default_postgres_connect_timeout_before_loading_config(
    monkeypatch: pytest.MonkeyPatch, existing: str | None, expected: str
) -> None:
    if existing is None:
        monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("PGCONNECT_TIMEOUT", existing)

    def check_timeout_before_config(*, config_path=None):
        assert os.environ["PGCONNECT_TIMEOUT"] == expected
        raise FileNotFoundError("stop before connecting")

    monkeypatch.setattr(
        "groundworkers.server.build_app_config", check_timeout_before_config
    )
    with pytest.raises(SystemExit):
        main([])
    assert os.environ["PGCONNECT_TIMEOUT"] == expected


def test_importing_groundworkers_does_not_set_postgres_connect_timeout() -> None:
    environment = os.environ.copy()
    environment.pop("PGCONNECT_TIMEOUT", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, groundworkers; print(os.environ.get('PGCONNECT_TIMEOUT', 'unset'))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.stdout.strip() == "unset"


def test_logging_reapplies_with_the_stack_once_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second call is what makes the [logging] section take effect."""
    calls: list[object] = []
    config = build_app_config_from_stack(_stack_without_backends())

    monkeypatch.setattr(
        "groundworkers.config.GroundworkersConfig.configure_logging",
        classmethod(lambda cls, cfg=None, *, verbosity=0, **kw: calls.append(cfg)),
    )
    monkeypatch.setattr(
        "groundworkers.server.build_app_config", lambda *, config_path=None: config
    )
    monkeypatch.setattr(
        "groundworkers.server.build_application",
        lambda cfg: SimpleNamespace(
            plugins={}, plugin_issues={}, plugin_build_seconds={}
        ),
    )
    monkeypatch.setattr(
        "groundworkers.server.create_server", lambda cfg, app: _DescribeStub()
    )

    main(["--describe"])

    assert calls == [None, config.stack]


class _DescribeStub:
    health_monitor = None

    def describe_instructions(self):
        return {"present": False, "chars": 0, "sections": []}

    def describe_tools(self):
        return []

    def describe_prompts(self):
        return []

    def describe_resources(self):
        return []
