from __future__ import annotations

import asyncio
import json
import time
from threading import Event

from groundworkers.app import Adapters, build_application
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.server import create_server
from groundworkers.tools.backend_health import (
    BackendHealthMonitor,
    HealthProbeLimits,
    run_daemon_thread,
)
from groundworkers.tools.system_tools import register_system_tools
from tests.support.mcp_test_utils import create_mcp_app, mcp_request
from tests.support.stack_config import build_cdm_stack


def _server(probe, *, refresh_timeout: float = 0.02) -> GroundworkersMCPServer:
    server = GroundworkersMCPServer("backend-health")

    @server.tool("system_status", required_backends=())
    def system_status():
        return {"ok": True}

    @server.tool("concept_get", required_backends=("omop_graph",))
    def concept_get():
        return {"concept_id": 1}

    with server.plugin_registration("unscoped-plugin"):

        @server.tool("plugin_probe")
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

        @server.tool("unscoped_plugin_tool")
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
