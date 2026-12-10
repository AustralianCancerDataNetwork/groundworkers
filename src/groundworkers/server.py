# Imports below ``load_environment`` are intentionally delayed until the
# application config locator has been resolved.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from threading import Event, Thread
from typing import Any, Literal, cast, get_args

from groundworkers._env import (
    ENV_CONFIG_PATH,
    load_environment,
    rejected_config_path,
)

# oa-configurator reads its default path during import. Resolve the application
# locator before importing any Groundworkers module that imports it, while
# keeping ordinary ``import groundworkers`` side-effect free.
load_environment()

from oa_configurator import (
    CDMDatabaseConfig,
    ConfigurationError,
    GenericDatabaseConfig,
    PackageConfigBase,
    RefTo,
    load_stack_config,
)

from groundworkers.adapters.llm import LLMAdapter
from groundworkers.app import GroundworkersApp, build_application
from groundworkers.base.effects import ToolEffectPolicy
from groundworkers.base.errors import scrub_error_message
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.bootstrap import DatabaseUnavailableError, build_app_config
from groundworkers.config import AppConfig, GroundworkersConfig
from groundworkers.plugins import resolve_append_database
from groundworkers.services.knowledge import KnowledgeCatalogue
from groundworkers.tools.backend_health import BackendHealth
from groundworkers.tools.concept_tools import (
    register_concept_list_tool,
    register_concept_tools,
)
from groundworkers.tools.domain_tools import register_domain_tools
from groundworkers.tools.embedding_tools import (
    register_embedding_resources,
    register_embedding_tools,
)
from groundworkers.tools.knowledge_tools import register_knowledge_tools
from groundworkers.tools.mapping_tools import register_mapping_tools
from groundworkers.tools.resolver_tools import register_resolver_tools
from groundworkers.tools.search_tools import register_search_tools
from groundworkers.tools.source_planning_tools import (
    register_source_planning_resources,
    register_source_planning_tools,
)
from groundworkers.tools.system_tools import (
    register_system_resources,
    register_system_tools,
)
from groundworkers.tools.text_tools import register_text_prompts, register_text_tools
from groundworkers.transports.rest import create_rest_app

# Mirrors GroundworkersMCPServer.run; `rest` is handled before this point and is not
# an MCP transport. mcp_transport is a free-form string, so a value that
# never passed through argparse still has to be validated here.
MCPTransport = Literal["stdio", "sse", "streamable-http"]
_MCP_TRANSPORTS: tuple[str, ...] = get_args(MCPTransport)
logger = logging.getLogger(__name__)
DEFAULT_PGCONNECT_TIMEOUT = "20"
LLM_STARTUP_CHECK_TIMEOUT_SECONDS = 5.0


def _llm_startup_status(
    adapter: LLMAdapter,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Check model reachability without allowing a provider to stall startup."""
    finished = Event()
    result: dict[str, Any] = {}

    def check() -> None:
        try:
            result.update(adapter.status())
        except Exception as exc:
            result["detail"] = f"LLM status failed with {type(exc).__name__}."
        finally:
            # The check runs on this thread's own event loop. Async clients built
            # here keep connections bound to that loop, so tool calls on the
            # server loop must get a fresh backend.
            adapter.close()
            finished.set()

    Thread(target=check, name="groundworkers-llm-startup-check", daemon=True).start()
    if not finished.wait(LLM_STARTUP_CHECK_TIMEOUT_SECONDS):
        return (
            False,
            f"LLM health check timed out after {LLM_STARTUP_CHECK_TIMEOUT_SECONDS:g} seconds.",
            {},
        )
    return bool(result.get("available")), result.get("detail"), {
        key: result.get(key)
        for key in ("provider", "default_model", "structured_output_supported")
    }


def create_server(
    config: AppConfig,
    application: GroundworkersApp | None = None,
) -> GroundworkersMCPServer:
    settings = config.groundworkers
    server = GroundworkersMCPServer(
        settings.app_name,
        effect_policy=ToolEffectPolicy(
            allowed=frozenset(settings.allow_effect_classes),
            minimum_principal=settings.append_min_principal,
            service_principal=settings.service_principal,
            allow_undeclared=settings.allow_undeclared_plugin_tools,
        ),
    )
    app = application or build_application(config)
    if app.services.graph is not None:
        register_concept_tools(server, app.services.graph)
    if app.services.vocab is not None:
        register_search_tools(server, app.services.vocab)
        register_concept_list_tool(server, app.services.vocab)
        if app.services.mapping is not None:
            register_mapping_tools(server, app.services.mapping)
    if app.services.grounding is not None:
        register_resolver_tools(server, app.services.grounding)

    if app.adapters.omop_emb is not None:
        register_embedding_tools(server, app.adapters.omop_emb, app.services.vocab)
        register_embedding_resources(server, app.adapters.omop_emb)
    if app.services.text is not None:
        register_text_tools(server, app.services.text)
    if app.services.domain is not None:
        register_domain_tools(server, app.services.domain)
    if app.services.source_planning is not None:
        register_source_planning_tools(server, app.services.source_planning)
    register_source_planning_resources(server)
    catalogue = app.services.knowledge or KnowledgeCatalogue.with_bundled(
        config.knowledge_roots
    )
    register_knowledge_tools(server, catalogue)
    register_text_prompts(server)
    register_system_tools(
        server,
        app.adapters,
        vocab_service=app.services.vocab,
        plugins=app.plugins,
        plugin_issues=app.plugin_issues,
        plugin_build_seconds=app.plugin_build_seconds,
        plugin_tiers=app.plugin_tiers,
        llm_startup_probe=_llm_startup_status,
    )
    register_system_resources(server, config, app.adapters.omop_graph)

    plugin_configs = getattr(app, "plugin_configs", {})
    for plugin in app.plugin_definitions:
        state = app.plugins.get(plugin.name)
        if state is not None:
            try:
                with server.plugin_registration(
                    plugin.name,
                    resolve_write_target=partial(
                        _plugin_write_target,
                        config,
                        plugin_configs.get(plugin.name),
                    ),
                ):
                    plugin.register(server, state)
            except Exception:
                logger.exception(
                    "Groundworkers plugin %s failed during MCP registration.",
                    plugin.name,
                )
                app.plugin_issues[plugin.name] = "plugin registration failed"
                app.plugins.pop(plugin.name, None)

    # The first tool list or call runs the startup checks on the serving loop.
    server.health_monitor.on_started = _warn_if_llm_hidden
    return server


def _warn_if_llm_hidden(health: Mapping[str, BackendHealth]) -> None:
    llm_health = health.get("llm")
    if llm_health is not None and not llm_health.available:
        logger.warning("LLM is unavailable; hiding LLM tools: %s", llm_health.detail)


def _plugin_write_target(
    config: AppConfig, plugin_config: PackageConfigBase | None, field_name: str
) -> str:
    if plugin_config is None:
        raise ValueError("An append tool requires a validated plugin configuration.")
    field = type(plugin_config).model_fields.get(field_name)
    if field is None or not any(
        isinstance(marker, RefTo)
        and issubclass(marker.target, (GenericDatabaseConfig, CDMDatabaseConfig))
        for marker in field.metadata
    ):
        raise ValueError(
            "writes_to must reference a plugin database configuration field."
        )
    name = getattr(plugin_config, field_name)
    if not isinstance(name, str):
        raise ValueError("The plugin write database must be configured.")
    target = resolve_append_database(config, name)
    schema = target.schema_for_role()
    return f"{name}/{schema}" if schema else name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Groundworkers or check installed plugin configuration."
    )
    parser.add_argument(
        "--config-path",
        help="Path to the shared OMOP stack config TOML. Defaults to OA_CONFIG_PATH or ~/.config/omop/config.toml.",
    )
    parser.add_argument(
        "--describe", action="store_true", help="Print configured tools and exit"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG). Logs go to stderr, "
        "so they never interfere with the stdio MCP transport.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http", "rest"],
        help="Transport override. Defaults to tools.groundworkers.mcp_transport for MCP runtimes.",
    )
    parser.add_argument("--host", help="Bind host override for HTTP transports.")
    parser.add_argument(
        "--port", type=int, help="Bind port override for HTTP transports."
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch the interactive Groundworkers setup TUI and exit.",
    )
    parser.add_argument(
        "--config-read-only",
        action="store_true",
        help=(
            "Treat the supplied configuration as copied or container-managed; "
            "TUI configuration edits are disabled."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["serve", "tui", "lint-plugins"],
        help="Optional command: 'tui' opens setup; 'lint-plugins' checks plugin settings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PGCONNECT_TIMEOUT", DEFAULT_PGCONNECT_TIMEOUT)
    args = parse_args(argv)
    # Configured before the stack is loaded, so oa-configurator's own load-time
    # warnings (a config file with loose permissions, for one) are formatted and
    # redacted rather than falling through to Python's bare last-resort handler.
    # Re-applied with the stack below once its [logging] section is readable;
    # configure_logging is documented as idempotent.
    GroundworkersConfig.configure_logging(verbosity=args.verbose)
    if args.tui or args.command == "tui":
        # The console reports a rejected OA_CONFIG_PATH itself, by opening the
        # location wizard on it, so it is not an error here.
        if args.config_read_only:
            _launch_groundworkers_tui(
                config_path=args.config_path,
                read_only=True,
            )
        else:
            _launch_groundworkers_tui(config_path=args.config_path)
        return
    if args.command == "lint-plugins":
        _lint_plugins(args.config_path)
        return
    if args.config_path is None:
        _require_usable_config_path()
    else:
        _set_explicit_config_path(args.config_path)
    try:
        config = build_app_config(config_path=args.config_path)
    except (
        ConfigurationError,
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        raise SystemExit(
            _configuration_failure(exc, config_path=args.config_path)
        ) from None
    # Now that the stack is loaded, its [logging] section takes precedence, and
    # the namespaces GroundworkersConfig declares (omop_graph, omop_emb) are
    # configured alongside groundworkers' own.
    GroundworkersConfig.configure_logging(config.stack, verbosity=args.verbose)
    application = build_application(config)
    server = create_server(config, application)
    if args.describe:
        # --describe exits without serving, so its checks can use their own loop.
        if server.health_monitor is not None:
            asyncio.run(server.health_monitor.startup())
        print(
            json.dumps(
                {
                    "config": config.describe(),
                    "instructions": server.describe_instructions(),
                    "tools": server.describe_tools(),
                    "prompts": server.describe_prompts(),
                    "resources": server.describe_resources(),
                    "plugins": sorted(application.plugins),
                    "plugin_issues": dict(sorted(application.plugin_issues.items())),
                },
                indent=2,
            )
        )
        return
    transport = args.transport or config.groundworkers.mcp_transport
    if transport == "rest":
        run_rest_api(
            config,
            application,
            host=args.host or config.groundworkers.rest_host,
            port=args.port or config.groundworkers.rest_port,
        )
        return
    if transport not in _MCP_TRANSPORTS:
        raise SystemExit(
            f"Unsupported MCP transport {transport!r}; expected one of "
            f"{', '.join(_MCP_TRANSPORTS)} or 'rest'."
        )
    host = args.host or config.groundworkers.mcp_host
    port = args.port or config.groundworkers.mcp_port
    server.run(transport=cast(MCPTransport, transport), host=host, port=port)


def _lint_plugins(config_path: str | None) -> None:
    """Run installed plugin linters without building runtime services."""

    from groundworkers.plugins import (
        GroundworkersPluginLinter,
        PluginLintDiagnostic,
        PluginLintReport,
        PluginLintSeverity,
        discover_plugins,
        lint_plugin_config,
    )

    if config_path is None:
        _require_usable_config_path()
    else:
        _set_explicit_config_path(config_path)
    try:
        stack = load_stack_config(config_path)
    except (
        ConfigurationError,
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        raise SystemExit(_configuration_failure(exc, config_path=config_path)) from None

    reports: list[PluginLintReport] = []
    skipped: list[str] = []
    plugins, _ = discover_plugins()
    for plugin in plugins:
        if not isinstance(plugin, GroundworkersPluginLinter):
            skipped.append(plugin.name)
            continue

        config = None
        if plugin.config_cls is not None:
            try:
                config = plugin.config_cls.validate_candidate(stack)
            except ConfigurationError:
                reports.append(
                    PluginLintReport(
                        plugin=plugin.name,
                        diagnostics=(
                            PluginLintDiagnostic(
                                code="plugin.config_invalid",
                                severity=PluginLintSeverity.ERROR,
                                message=(
                                    "Plugin configuration is invalid; review the "
                                    "corresponding tools section in the stack config."
                                ),
                                path=f"tools.{plugin.name}",
                            ),
                        ),
                    )
                )
                continue

        report = lint_plugin_config(plugin, config)
        if report is not None:
            reports.append(report)

    valid = all(report.valid for report in reports)
    result = {
        "valid": valid,
        "checked": len(reports),
        "skipped": sorted(skipped),
        "reports": [report.as_dict() for report in reports],
    }
    print(json.dumps(result, indent=2))
    if not valid:
        raise SystemExit(1)


def _set_explicit_config_path(config_path: str) -> None:
    """Make relative plugin-owned paths resolve beside the selected stack file."""

    os.environ[ENV_CONFIG_PATH] = str(Path(config_path).expanduser().resolve())


def _require_usable_config_path() -> None:
    """Refuse to serve from a fallback the operator did not ask for.

    ``OA_CONFIG_PATH`` naming a file that is not there used to kill the process
    inside an import, before argparse; it is now dropped early so the console can
    offer to fix it. For a server that leaves the default path in its place,
    which would answer questions from the wrong vocabulary rather than not
    answering them. Say so and stop.
    """

    rejected = rejected_config_path()
    if rejected is None:
        return
    raise SystemExit(
        f"{ENV_CONFIG_PATH} points at {rejected}, which is not an existing .toml "
        "file. Correct it, pass --config-path, or run 'groundworkers tui' to "
        "choose a configuration location."
    )


def _launch_groundworkers_tui(
    *, config_path: str | None, read_only: bool = False
) -> None:
    from groundworkers.application.setup.models import (
        ConfigurationOwnership,
        OwnershipMode,
    )
    from groundworkers.tui import run_groundworkers_tui

    ownership = ConfigurationOwnership(
        mode=(
            OwnershipMode.DERIVED_READ_ONLY
            if read_only
            else OwnershipMode.AUTHORITATIVE
        ),
        source_label=(
            "Supplied copied/container configuration"
            if read_only
            else "Local stack configuration"
        ),
        guidance=(
            "This configuration is supplied by its controlling container or deployment; "
            "edit that source to change it."
            if read_only
            else "This file can be edited by the setup console."
        ),
    )

    run_groundworkers_tui(config_path=config_path, ownership=ownership)


def _configuration_failure(
    exc: Exception,
    *,
    config_path: str | None,
) -> str:
    """Render a concise, secret-safe config error with the exact recovery path."""

    selected = config_path or "the default configuration path"
    recovery = "groundworkers tui"
    if config_path is not None:
        recovery += f" --config-path {config_path}"
    if isinstance(exc, FileNotFoundError) or "Config file not found" in str(exc):
        detail = f"Configuration file not found at {selected}."
    elif "Malformed TOML" in str(exc):
        detail = f"Configuration at {selected} is not valid TOML."
    elif isinstance(exc, DatabaseUnavailableError):
        detail = " ".join(scrub_error_message(str(exc)).splitlines()).strip()
    elif isinstance(exc, (ConfigurationError, ValueError)):
        detail = f"Configuration at {selected} is incomplete or invalid."
        first_line = scrub_error_message(str(exc).splitlines()[0]).strip()
        if first_line:
            detail += f" {first_line}"
    else:
        detail = f"Configuration at {selected} could not be loaded."
    if isinstance(exc, DatabaseUnavailableError):
        return detail
    return f"{detail} Run '{recovery}' to choose or repair it."


def run_rest_api(
    config: AppConfig,
    application: GroundworkersApp,
    *,
    host: str,
    port: int,
) -> None:
    os.environ.setdefault("PGCONNECT_TIMEOUT", DEFAULT_PGCONNECT_TIMEOUT)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "REST transport requires FastAPI and uvicorn. Install the project dependencies first."
        ) from exc

    api = create_rest_app(
        application,
        base_path=config.groundworkers.rest_base_path,
    )
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    main()
