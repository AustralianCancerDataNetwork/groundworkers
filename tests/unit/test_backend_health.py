from __future__ import annotations

import asyncio
import json
import time
from threading import Event

from groundworkers.app import Adapters, build_application
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.server import create_server
from groundworkers.services.text import TextService
from groundworkers.tools.backend_health import (
    BackendHealthMonitor,
    HealthProbeLimits,
    run_daemon_thread,
)
from groundworkers.tools.system_tools import register_system_tools
from tests.support.mcp_test_utils import create_mcp_app, mcp_request
from tests.support.stack_config import add_chat_model, build_cdm_stack


class LoopBoundClient:
    def __init__(self, loop, loops: list) -> None:
        self.loop = loop
        loops.append(loop)
        self.used_loops: list = []

    async def request(self) -> None:
        loop = asyncio.get_running_loop()
        self.used_loops.append(loop)
        if self.loop.is_closed() or self.loop is not loop:
            self.loop = loop
            raise RuntimeError("Event loop is closed")


class LoopBoundEmbeddingAdapter:
    """Holds one async client for the life of the app, like the shared model backend."""

    def __init__(self) -> None:
        self.client: LoopBoundClient | None = None
        self.client_loops: list = []
        self.clients: list[LoopBoundClient] = []
        self.async_probe_calls = 0

    def has_model_backend(self) -> bool:
        return True

    def probe_store(self) -> dict:
        return {"available": True, "backend_type": "test", "model_count": 1}

    def _client(self) -> LoopBoundClient:
        if self.client is None:
            self.client = LoopBoundClient(asyncio.get_running_loop(), self.client_loops)
            self.clients.append(self.client)
        return self.client

    async def async_probe_live_query(self) -> tuple[bool, None]:
        self.async_probe_calls += 1
        await self._client().request()
        return True, None

    async def async_search(self, **kwargs) -> dict:
        await self._client().request()
        return {
            "query_text": kwargs["query"],
            "model_name": "loop-bound-test",
            "results": [],
        }

    def close(self) -> None:
        pass


class LoopBoundLLMAdapter:
    def __init__(self) -> None:
        self.client: LoopBoundClient | None = None
        self.client_loops: list = []
        self.clients: list[LoopBoundClient] = []

    def _client(self) -> LoopBoundClient:
        if self.client is None:
            self.client = LoopBoundClient(asyncio.get_running_loop(), self.client_loops)
            self.clients.append(self.client)
        return self.client

    def status(self) -> dict:
        async def probe() -> None:
            await self._client().request()

        asyncio.run(probe())
        return {"available": True, "detail": None}

    def close(self) -> None:
        self.client = None

    async def async_complete_structured(self, *args, **kwargs) -> dict:
        await self._client().request()
        return {
            "normalized": "Type 2 Diabetes Mellitus",
            "original": "T2DM",
            "confidence": "high",
            "notes": None,
        }


def _server(probe, *, refresh_timeout: float = 0.02) -> GroundworkersMCPServer:
    server = GroundworkersMCPServer("backend-health")

    @server.tool("system_status", required_backends=())
    def system_status():
        return {"ok": True}

    @server.tool("concept_get", required_backends=("omop_graph",))
    def concept_get():
        return {"concept_id": 1}

    with server.plugin_registration("unscoped-plugin"):

        @server.tool("plugin_probe", effect_class="read")
        def plugin_probe():
            return {"ok": True}

    monitor = BackendHealthMonitor(
        {"omop_graph": probe, "omop_emb": None, "llm": None},
        HealthProbeLimits(
            startup_seconds=refresh_timeout,
            refresh_seconds=refresh_timeout,
        ),
    )
    server.health_monitor = monitor
    asyncio.run(monitor.startup())
    return server


def test_mcp_listing_and_calls_use_backend_health():
    async def down():
        return False, "database refused the connection", {}

    server = _server(down)
    app = create_mcp_app(server)
    described = server.describe_tools()
    assert described["concept_get"]["available"] is False
    assert "omop_graph" in described["concept_get"]["hidden_reason"]
    tools = asyncio.run(mcp_request(app))
    names = {tool.name for tool in tools.tools}
    assert "concept_get" not in names
    assert {"system_status", "plugin_probe"} <= names

    result = asyncio.run(mcp_request(app, name="concept_get"))
    assert result.isError is True
    body = json.loads(result.content[0].text)
    assert body == {
        "error": True,
        "code": "BACKEND_UNAVAIL",
        "message": "omop_graph backend is unavailable: database refused the connection",
        "retryable": True,
    }


def test_graph_outage_keeps_status_and_knowledge_tools_on_the_wire():
    class DownGraph:
        embedding_resolver_active = False

        def probe(self):
            return False, "database refused the connection"

    config = build_app_config_from_stack(build_cdm_stack())
    application = build_application(config)
    application.adapters.omop_graph = DownGraph()  # type: ignore[assignment]
    server = create_server(config, application)
    app = create_mcp_app(server)
    tools = asyncio.run(mcp_request(app))
    names = {tool.name for tool in tools.tools}
    assert "concept_get" not in names
    assert "system_vocabulary_catalogue" not in names
    assert {"system_status", "knowledge_catalogue", "knowledge_pack"} <= names

    status_result = asyncio.run(mcp_request(app, name="system_status"))
    graph_status = json.loads(status_result.content[0].text)["components"]["omop_graph"]
    assert "concept_get" in graph_status["hidden_tools"]

    result = asyncio.run(mcp_request(app, name="concept_get"))
    assert result.isError is True
    body = json.loads(result.content[0].text)
    assert body["code"] == "BACKEND_UNAVAIL"
    assert body["retryable"] is True
    assert "omop_graph" in body["message"]
    assert "database refused" in body["message"]
    assert "target" not in body


def test_unscoped_plugin_remains_listed_and_is_reported_by_system_status():
    server = GroundworkersMCPServer("plugin-health")
    with server.plugin_registration("unscoped-plugin"):

        @server.tool("unscoped_plugin_tool", effect_class="read")
        def plugin_tool():
            return {"ok": True}

    register_system_tools(server, Adapters())
    status = server.call("system_status")
    assert status["components"]["plugin_tools_without_backend_requirements"] == [
        "unscoped_plugin_tool"
    ]

    tools = asyncio.run(mcp_request(create_mcp_app(server)))
    assert "unscoped_plugin_tool" in {tool.name for tool in tools.tools}


def test_startup_timeout_is_reported_and_bounded():
    async def hangs():
        await asyncio.sleep(10)

    server = _server(hangs, refresh_timeout=0.02)
    result = server.health_monitor.cached("omop_graph")
    assert result.available is False
    assert "timed out" in result.detail


def test_startup_probes_configured_backends_concurrently():
    async def probe():
        await asyncio.sleep(0.04)
        return True, None, {}

    monitor = BackendHealthMonitor(
        {"omop_graph": probe, "omop_emb": probe, "llm": probe},
        HealthProbeLimits(startup_seconds=0.1),
    )
    started = time.perf_counter()
    results = asyncio.run(monitor.startup())
    assert time.perf_counter() - started < 0.1
    assert all(result.available for result in results.values())


def _loop_bound_embedding_server():
    config = build_app_config_from_stack(build_cdm_stack())
    application = build_application(config)
    adapter = LoopBoundEmbeddingAdapter()
    application.adapters.omop_emb = adapter  # type: ignore[assignment]
    server = create_server(config, application)
    return adapter, server, create_mcp_app(server)


def test_first_embedding_search_uses_a_client_created_on_its_loop():
    adapter, _, app = _loop_bound_embedding_server()
    assert adapter.async_probe_calls == 0

    result = asyncio.run(
        mcp_request(
            app,
            name="embedding_search",
            arguments={"query": "type 2 diabetes mellitus", "limit": 3},
        )
    )

    assert result.isError is False
    assert json.loads(result.content[0].text)["query_text"] == "type 2 diabetes mellitus"
    assert adapter.async_probe_calls == 1
    assert len(adapter.clients) == 1
    assert set(adapter.clients[0].used_loops) == {adapter.client_loops[0]}


def test_embedding_recheck_keeps_the_serving_loop_client_usable():
    adapter, server, app = _loop_bound_embedding_server()

    async def search_recheck_search():
        first = await mcp_request(
            app, name="embedding_search", arguments={"query": "first", "limit": 3}
        )
        server.health_monitor.limits = HealthProbeLimits(cache_seconds=0)
        health = await server.health_monitor.get("omop_emb")
        second = await mcp_request(
            app, name="embedding_search", arguments={"query": "second", "limit": 3}
        )
        return first, health, second

    first, health, second = asyncio.run(search_recheck_search())

    assert first.isError is False
    assert health.available is True
    assert second.isError is False
    assert adapter.async_probe_calls >= 2
    assert len(adapter.clients) == 1


def test_first_text_normalize_uses_a_client_created_on_its_loop():
    stack = build_cdm_stack()
    add_chat_model(stack)
    config = build_app_config_from_stack(stack)
    application = build_application(config)
    adapter = LoopBoundLLMAdapter()
    application.adapters.llm = adapter  # type: ignore[assignment]
    application.services.text = TextService(adapter)  # type: ignore[arg-type]
    server = create_server(config, application)
    app = create_mcp_app(server)

    result = asyncio.run(
        mcp_request(
            app,
            name="text_normalize",
            arguments={"text": "T2DM"},
        )
    )

    assert result.isError is False
    assert json.loads(result.content[0].text)["normalized"] == "Type 2 Diabetes Mellitus"
    assert len(adapter.client_loops) == 2
    assert adapter.client_loops[0].is_closed()
    assert adapter.clients[1].used_loops == [adapter.client_loops[1]]


def test_timed_out_blocking_probe_does_not_hold_startup_loop_open():
    release = Event()

    def blocking_probe():
        release.wait()
        return True

    async def bounded():
        try:
            return await asyncio.wait_for(run_daemon_thread(blocking_probe), timeout=0.01)
        except TimeoutError:
            return False

    assert asyncio.run(bounded()) is False
    release.set()


def test_stale_health_recovers_tools_without_restarting(monkeypatch):
    now = 100.0
    clock = type("Clock", (), {"monotonic": staticmethod(lambda: now)})
    monkeypatch.setattr("groundworkers.tools.backend_health.time", clock)
    available = False

    async def probe():
        return available, None if available else "offline", {}

    server = _server(probe)
    app = create_mcp_app(server)
    available = True
    now += 31
    tools = asyncio.run(mcp_request(app))
    assert "concept_get" in {tool.name for tool in tools.tools}


def test_concurrent_stale_lists_share_one_probe(monkeypatch):
    now = 100.0
    clock = type("Clock", (), {"monotonic": staticmethod(lambda: now)})
    monkeypatch.setattr("groundworkers.tools.backend_health.time", clock)
    calls = 0

    async def probe():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return True, None, {}

    server = _server(probe)
    app = create_mcp_app(server)
    assert calls == 1
    now += 31

    results = asyncio.run(mcp_request(app, list_count=8))
    assert calls == 2
    assert all("concept_get" in {tool.name for tool in result.tools} for result in results)



def test_tool_call_refreshes_only_its_own_backends(monkeypatch):
    now = 100.0
    clock = type("Clock", (), {"monotonic": staticmethod(lambda: now)})
    monkeypatch.setattr("groundworkers.tools.backend_health.time", clock)
    calls = {"omop_graph": 0, "llm": 0}

    def counting_probe(backend):
        async def probe():
            calls[backend] += 1
            return True, None, {}

        return probe

    server = GroundworkersMCPServer("backend-health")

    @server.tool("concept_get", required_backends=("omop_graph",))
    def concept_get():
        return {"concept_id": 1}

    monitor = BackendHealthMonitor(
        {
            "omop_graph": counting_probe("omop_graph"),
            "omop_emb": None,
            "llm": counting_probe("llm"),
        }
    )
    server.health_monitor = monitor
    asyncio.run(monitor.startup())
    app = create_mcp_app(server)
    now += 31

    # The MCP client lists tools before a call, which refreshes every backend.
    # Drive the server's call boundary directly to isolate the call path.
    result = asyncio.run(app._tool_manager.call_tool("concept_get", {}))

    assert result == {"concept_id": 1}
    assert calls == {"omop_graph": 2, "llm": 1}
