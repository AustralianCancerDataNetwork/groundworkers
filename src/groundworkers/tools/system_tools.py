"""System-level MCP tools and resources.

Tools are always registered regardless of adapter availability, so
callers always get a structured response (never "unknown tool").

Tools:
  system_status — reports availability of every configured backend.
  system_vocabulary_catalogue — returns the full OMOP vocabulary/domain/class
    catalogue from the omop-graph backend. Requires omop_graph to be configured.

Resources:
  config://active — sanitised view of the active server configuration.
  vocabularies://catalogue — full OMOP vocabulary/domain/concept-class
    catalogue with concept counts. Requires omop_graph to be configured.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.app import Adapters
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.config import AppConfig
from groundworkers.services.vocab import VocabService
from groundworkers.tools.backend_health import BackendHealthMonitor, run_daemon_thread
from groundworkers.toolsets import Toolset

LLMStartupProbe = Callable[[Any], tuple[bool, str | None, dict[str, Any]]]


def register_system_resources(
    server: GroundworkersMCPServer,
    config: AppConfig,
    graph_adapter: OmopGraphAdapter | None = None,
) -> None:
    @server.resource(
        "config://active",
        description=(
            "Sanitised view of the active server configuration: which adapters are "
            "wired up (omop_graph, omop_emb, llm), their key settings, and the "
            "effective min_fulltext_overlap. API keys are masked."
        ),
    )
    def active_config() -> str:
        return json.dumps(config.describe())

    @server.resource(
        "vocabularies://catalogue",
        description=(
            "Full OMOP vocabulary/domain/concept-class catalogue with concept counts. "
            "Read this before filtering searches by vocabulary or domain. "
            # vocabularies://{vocabulary_id} is reserved for per-vocabulary detail slices.
            "Requires omop_graph to be configured."
        ),
    )
    def vocabularies_catalogue() -> str:
        if graph_adapter is None:
            return json.dumps(
                {
                    "error": True,
                    "code": "BACKEND_UNAVAIL",
                    "message": "omop_graph backend is not configured",
                }
            )
        try:
            return json.dumps(graph_adapter.get_vocabulary_catalogue())
        except GroundworkersError as exc:
            return json.dumps(exc.to_dict())
        except Exception as exc:
            return json.dumps(
                {
                    "error": True,
                    "code": "INTERNAL_ERROR",
                    "message": f"Vocabulary catalogue failed with {type(exc).__name__}.",
                }
            )


def register_system_tools(
    server: GroundworkersMCPServer,
    adapters: Adapters | None = None,
    *,
    vocab_service: VocabService | None = None,
    plugins: Mapping[str, object] | None = None,
    plugin_issues: Mapping[str, str] | None = None,
    plugin_build_seconds: Mapping[str, float] | None = None,
    plugin_tiers: Mapping[str, str] | None = None,
    llm_startup_probe: LLMStartupProbe | None = None,
) -> None:
    adapters = adapters or Adapters()
    graph_adapter = adapters.omop_graph
    if server.health_monitor is None:
        server.health_monitor = create_backend_health_monitor(
            adapters, vocab_service, llm_startup_probe
        )
    monitor = server.health_monitor

    @server.tool(
        "system_status",
        toolsets=(Toolset.SYSTEM,),
        required_backends=(),
        cost_class="point",
        data_class="vocabulary",
    )
    async def system_status() -> dict[str, Any]:
        """Health of each configured backend (overall: healthy, degraded or unavailable) and a
        list of loaded plugins and plugin issues. Call it when a capability seems missing."""
        # Backend health and these details come from the same bounded probe cache
        # used by MCP tool discovery.
        components: dict[str, Any] = {}
        health = await monitor.get_all()
        hidden = server.health_hidden_tool_reasons(health)
        for backend, result in health.items():
            detail = result.detail
            component: dict[str, Any] = {
                "available": result.available,
                "detail": detail,
                "checked_at": result.checked_at,
                "hidden_tools": sorted(
                    name
                    for name in hidden
                    if backend in (server._tool_metadata[name].required_backends or ())
                ),
                **dict(result.extra),
            }
            if backend == "omop_graph":
                component.setdefault("fulltext_available", None)
                component.setdefault("fulltext_detail", None)
                component.setdefault("embedding_resolver_active", False)
                component["db_connected"] = result.available
            if backend == "omop_emb":
                component.update(
                    {
                        "store_available": component.get("store_available", False),
                        "live_query_available": component.get("live_query_available"),
                        "backend_type": component.get("backend_type"),
                        "model_count": component.get("model_count", 0),
                        "model_backend_configured": component.get(
                            "model_backend_configured",
                            adapters.embedding_configuration_detail is not None
                            or (
                                adapters.omop_emb.has_model_backend()
                                if adapters.omop_emb is not None
                                else False
                            ),
                        ),
                    }
                )
            if backend == "llm":
                for field in (
                    "provider",
                    "default_model",
                    "structured_output_supported",
                ):
                    component.setdefault(field, None)
            components[backend] = component
        embedding = components.get("omop_emb")
        graph = components.get("omop_graph")
        if (
            embedding is not None
            and embedding.get("live_query_available") is False
            and graph is not None
        ):
            graph["embedding_resolver_active"] = False
        components["plugin_tools_without_backend_requirements"] = sorted(
            name
            for name, metadata in server._tool_metadata.items()
            if metadata.required_backends is None
            and any(toolset.startswith("plugin:") for toolset in metadata.toolsets)
        )

        configured = [
            result
            for name, result in health.items()
            if monitor.probes[name] is not None
        ]
        if not configured:
            overall = "unavailable"
        elif all(value.available for value in configured):
            overall = "healthy"
        elif any(value.available for value in configured):
            overall = "degraded"
        else:
            overall = "unavailable"

        components["plugins"] = {
            "loaded": sorted(plugins or {}),
            "issues": dict(sorted((plugin_issues or {}).items())),
            "append_tools": {
                name: metadata.writes_to
                for name, metadata in sorted(server._tool_metadata.items())
                if metadata.effect_class == "append"
            },
            "excluded_tools": dict(sorted(server.excluded_tool_class_reasons.items())),
            "undeclared_effects": {
                name: server.excluded_tool_class_reasons.get(
                    name,
                    "Enabled by allow_undeclared_plugin_tools; write effects are unknown.",
                )
                for name in server.undeclared_effect_tools
            },
            "read_only_policy": not server.effect_policy.allow_undeclared
            and "append" not in server.effect_policy.allowed,
            "tiers": dict(sorted((plugin_tiers or {}).items())),
            "build_seconds": {
                name: round(seconds, 2)
                for name, seconds in sorted((plugin_build_seconds or {}).items())
            },
        }
        return {"overall": overall, "components": components}

    @server.tool(
        "system_vocabulary_catalogue",
        toolsets=(Toolset.SYSTEM,),
        required_backends=("omop_graph",),
        cost_class="scan",
        data_class="vocabulary",
    )
    def system_vocabulary_catalogue() -> dict[str, Any]:
        """Returns all OMOP vocabularies, domains, and concept classes."""
        if graph_adapter is None:
            return {
                "error": True,
                "code": "BACKEND_UNAVAIL",
                "message": "omop_graph backend is not configured",
            }
        try:
            return graph_adapter.get_vocabulary_catalogue()
        except GroundworkersError as exc:
            return exc.to_dict()


def create_backend_health_monitor(
    adapters: Adapters,
    vocab_service: VocabService | None,
    llm_startup_probe: LLMStartupProbe | None = None,
) -> BackendHealthMonitor:
    return BackendHealthMonitor(
        {
            "omop_graph": (
                partial(_probe_graph_backend, adapters.omop_graph, vocab_service)
                if adapters.omop_graph is not None
                else None
            ),
            "omop_emb": (
                partial(_probe_embedding_backend, adapters.omop_emb)
                if adapters.omop_emb is not None
                else None
            ),
            "llm": (
                partial(_probe_llm_backend, adapters.llm, llm_startup_probe)
                if adapters.llm is not None
                else None
            ),
        }
    )


async def _probe_graph_backend(graph, vocab_service):
    available, detail = await run_daemon_thread(graph.probe)
    fulltext_available = None
    fulltext_detail = None
    embedding_active = available and graph.embedding_resolver_active
    if available and vocab_service is not None:
        try:
            fulltext_available, fulltext_detail = await asyncio.wait_for(
                run_daemon_thread(vocab_service.probe_fulltext), timeout=2.0
            )
        except TimeoutError:
            fulltext_available = False
            fulltext_detail = "Full-text health check timed out after 2 seconds."
    return available, detail, {
        "fulltext_available": fulltext_available,
        "fulltext_detail": fulltext_detail,
        "embedding_resolver_active": embedding_active,
    }


async def _probe_embedding_backend(adapter):
    model_configured = adapter.has_model_backend()
    try:
        status = await run_daemon_thread(adapter.probe_store)
    except Exception as exc:
        return False, f"Embedding status failed with {type(exc).__name__}.", {
            "store_available": False,
            "live_query_available": None,
            "backend_type": None,
            "model_count": 0,
            "model_backend_configured": model_configured,
        }
    store_available = bool(status.get("available"))
    live_available = None
    detail = status.get("detail")
    live_probe = getattr(adapter, "async_probe_live_query", None)
    if store_available and model_configured and callable(live_probe):
        live_available, live_detail = await live_probe()
        if not live_available:
            detail = _join_details(detail, live_detail)
    return store_available and (live_available is None or live_available), detail, {
        "store_available": store_available,
        "live_query_available": live_available,
        "backend_type": status.get("backend_type"),
        "model_count": status.get("model_count", len(status.get("models", []))),
        "model_backend_configured": model_configured,
    }


async def _probe_llm_backend(adapter, startup_probe):
    if startup_probe is not None:
        return await run_daemon_thread(lambda: startup_probe(adapter))
    status = await run_daemon_thread(adapter.status)
    return bool(status.get("available")), status.get("detail"), {
        key: status.get(key)
        for key in ("provider", "default_model", "structured_output_supported")
    }


def _join_details(first: str | None, second: str | None) -> str | None:
    """Combine redacted health details without producing awkward separators."""

    if first and second:
        return f"{first} {second}"
    return first or second
