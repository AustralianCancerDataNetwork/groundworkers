"""Contract tests for the plugin loader.

Exercises the touchpoints described in docs/development/plugins.md using one
fake in-process plugin, monkeypatched in place of real entry-point discovery
-- a plugin author writes the same shape of test against their own plugin,
without needing a real installed entry point either.

FakePlugin requires the embedding vector store (a real, if optional,
prerequisite) rather than the CDM engine, because `AppConfig.cdm_engine` is
never `None` once a stack resolves at all -- there is no way to reach a
"prerequisite absent" state through it. The vector store is genuinely
optional, so it exercises the same branch a real plugin's "needs embeddings"
check would.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, cast

import pytest
from oa_configurator import PackageConfigBase, Resolver
from pydantic import Field

from groundworkers.app import build_application, verify_plugin_readiness
from groundworkers.base.errors import GroundworkersError
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.plugins import (
    GroundworkersPluginLinter,
    PluginConfigResolver,
    PluginContext,
    PluginLintDiagnostic,
    PluginLintReport,
    PluginLintSeverity,
    PluginReadinessField,
    PluginReadinessResult,
    PluginReadinessState,
    discover_plugins,
    lint_plugin_config,
    validate_plugin_identities,
)
from groundworkers.server import create_server
from tests.support.stack_config import (
    add_chat_model,
    build_cdm_stack,
    build_embedding_stack,
)


class FakePluginConfig(PackageConfigBase):
    tool_name: ClassVar[str] = "fake_plugin"

    greeting: str = Field(default="hello")
    retries: int = Field(default=1, ge=0)


class FakePlugin:
    """A minimal plugin: no adapter of its own, reuses the core vector store."""

    name = "fake_plugin"
    config_cls = FakePluginConfig

    def build(self, context: PluginContext, config: PackageConfigBase | None):
        if not isinstance(config, FakePluginConfig) or context.vector_store is None:
            return None
        return {"greeting": config.greeting, "vector_store": context.vector_store}

    def register(self, server, state) -> None:
        @server.tool("fake_plugin_greet", effect_class="read")
        def fake_plugin_greet() -> dict:
            return {"greeting": state["greeting"]}

        @server.tool("fake_plugin_fail", effect_class="read")
        def fake_plugin_fail() -> dict:
            raise GroundworkersError("NOT_FOUND", "nothing here")


class FakeReadinessPlugin(FakePlugin):
    def verify_readiness(self, state: object) -> PluginReadinessResult:
        assert isinstance(state, dict)
        return PluginReadinessResult(
            state=PluginReadinessState.READY,
            summary="Fake plugin is ready.",
            fields=(
                PluginReadinessField(
                    "vector_store",
                    "Vector store",
                    "Available",
                    PluginReadinessState.READY,
                    "The shared vector store is available.",
                ),
            ),
        )


class FakeLinterPlugin(FakePlugin):
    def lint_config(self, config: PackageConfigBase | None) -> PluginLintReport:
        assert isinstance(config, FakePluginConfig)
        return PluginLintReport(
            plugin=self.name,
            diagnostics=(
                PluginLintDiagnostic(
                    "fake.setting.warning",
                    PluginLintSeverity.WARNING,
                    "The setting is unusual.",
                    "tools.fake_plugin.greeting",
                ),
            ),
        )


class FailingLinterPlugin(FakeLinterPlugin):
    def lint_config(self, config: PackageConfigBase | None) -> PluginLintReport:
        raise RuntimeError("secret-token-must-not-be-logged")


class InvalidReportLinterPlugin(FakeLinterPlugin):
    def lint_config(self, config: PackageConfigBase | None) -> PluginLintReport:
        return PluginLintReport(plugin="another_plugin")


class MalformedReportLinterPlugin(FakeLinterPlugin):
    def lint_config(self, config: PackageConfigBase | None) -> PluginLintReport:
        return PluginLintReport(plugin=self.name, diagnostics=("invalid",))


def _embedding_stack(tmp_path: Path, extra: dict | None = None):
    stack = build_embedding_stack()
    stack.tools["groundworkers"]["trusted_plugins"] = ["fake_plugin"]
    # Redirect the sqlite-backed vector store off the real filesystem/cwd,
    # matching tests/test_server_registry.py's own embedding-stack fixtures.
    stack.connections["embedding_main"].database_name = str(tmp_path / "emb.db")
    if extra is not None:
        stack.tools["fake_plugin"] = dict(extra)
    return stack


def test_discover_plugins_returns_empty_controlled_registry(monkeypatch) -> None:
    """A core-only host has no plugins when the registry boundary is empty."""
    monkeypatch.setattr("groundworkers.plugins.entry_points", lambda **_kwargs: ())
    assert discover_plugins() == ([], {})


class FakeEntryPoint:
    def __init__(self, name: str, plugin=None, error: Exception | None = None) -> None:
        self.name = name
        self.plugin = plugin
        self.error = error

    def load(self):
        if self.error is not None:
            raise self.error
        return self.plugin


def test_discover_plugins_loads_one_and_multiple_plugins(monkeypatch) -> None:
    first, second = FakePlugin(), FakeReadinessPlugin()
    second.name = "readiness_plugin"
    second.config_cls = None
    registry = [FakeEntryPoint("first", first)]
    monkeypatch.setattr(
        "groundworkers.plugins.entry_points", lambda **_kwargs: registry
    )
    assert discover_plugins() == ([first], {})

    registry.append(FakeEntryPoint("second", second))
    assert discover_plugins() == ([first, second], {})


def test_broken_plugin_entry_point_does_not_hide_a_valid_plugin(monkeypatch) -> None:
    valid = FakePlugin()
    monkeypatch.setattr(
        "groundworkers.plugins.entry_points",
        lambda **_kwargs: (
            FakeEntryPoint("broken", error=ImportError("private exception details")),
            FakeEntryPoint("valid", valid),
        ),
    )

    assert discover_plugins() == ([valid], {"broken": "plugin import failed"})


def test_server_skips_every_duplicate_plugin_and_reports_discovery_issues(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class DuplicatePlugin(FakePlugin):
        name = "duplicate"
        config_cls = None

        def build(self, context, config):
            pytest.fail("A plugin with a duplicate name should never build")

    monkeypatch.setattr(
        "groundworkers.plugins.entry_points",
        lambda **_kwargs: (
            FakeEntryPoint("one", DuplicatePlugin()),
            FakeEntryPoint("valid", FakePlugin()),
            FakeEntryPoint("broken", error=ImportError("private exception details")),
            FakeEntryPoint("two", DuplicatePlugin()),
        ),
    )
    config = build_app_config_from_stack(_embedding_stack(tmp_path))
    app = build_application(config)
    server = create_server(config, app)

    assert "knowledge_catalogue" in server.list_tools()
    assert server.call("fake_plugin_greet") == {"greeting": "hello"}
    assert app.plugin_issues == {
        "broken": "plugin import failed",
        "duplicate": "duplicate plugin name",
    }
    assert server.call("system_status")["components"]["plugins"] == {
        "loaded": ["fake_plugin"],
        "issues": app.plugin_issues,
        "tiers": {"fake_plugin": "trusted"},
        "append_tools": {},
        "excluded_tools": {},
        "undeclared_effects": {},
        "read_only_policy": True,
        "build_seconds": {
            name: round(seconds, 2)
            for name, seconds in app.plugin_build_seconds.items()
        },
    }


@pytest.fixture
def installed_fake_plugin(monkeypatch):
    monkeypatch.setattr(
        "groundworkers.plugins.entry_points",
        lambda **_kwargs: (FakeEntryPoint("fake_plugin", FakePlugin()),),
    )


def test_plugin_context_can_be_constructed_without_a_host_plugin_name():
    resolver = PluginConfigResolver(Resolver(build_cdm_stack()))
    context = PluginContext(
        resolver=resolver,
        cdm_database=None,
        cdm_engine=None,
        vector_store=None,
        embedding_backend_factory=None,
        embedding_model_backend_factory=None,
        chat_backend_factory=None,
    )
    assert context.plugin_name is None
    assert context.cdm_engine is None
    assert context.resolver.resolve_database("cdm_db").name == "cdm_db"


@pytest.mark.parametrize("trusted", [False, True])
def test_plugin_context_grants_only_the_configured_tier(tmp_path, monkeypatch, trusted):
    class ContextPlugin(FakePlugin):
        def build(self, context, config):
            return context

    class AnotherPlugin(ContextPlugin):
        name = "another_plugin"
        config_cls = None

    monkeypatch.setattr(
        "groundworkers.app.discover_plugins",
        lambda: ([ContextPlugin(), AnotherPlugin()], {}),
    )
    stack = add_chat_model(_embedding_stack(tmp_path))
    stack.tools["groundworkers"]["trusted_plugins"] = ["fake_plugin"] if trusted else []
    stack.tools["fake_plugin"] = {
        "database": "embedding_db",
        "model": "embedding_model",
        "store": "embedding_store",
        "unconfigured": "absent_store",
        "nested": ["chat_model"],
    }
    stack.tools["another_plugin"] = {"database": "cdm_db"}
    config = build_app_config_from_stack(stack)
    app = build_application(config)

    context = app.plugins["fake_plugin"]
    assert isinstance(context, PluginContext)
    assert context.plugin_name == "fake_plugin"
    assert context.mapping_context is not None
    assert context.mapping_context.grounding_available
    assert context.knowledge_packs is not None
    assert context.knowledge_packs.get_pack("domain-routing") is not None
    assert context.resolver.resolve_database("embedding_db").name == "embedding_db"
    assert context.resolver.resolve_model("embedding_model").name == "embedding_model"
    assert (
        context.resolver.resolve_vector_store("embedding_store").name
        == "embedding_store"
    )
    other_context = app.plugins["another_plugin"]
    assert other_context.resolver.resolve_database("cdm_db").name == "cdm_db"
    with pytest.raises(
        GroundworkersError, match=r"embedding_db.*outside the plugin's config"
    ):
        other_context.resolver.resolve_database("embedding_db")

    host_handles = {
        "cdm_database": config.cdm_database,
        "cdm_engine": config.cdm_engine,
        "cdm_session_factory": config.cdm_session_factory,
        "cdm_vocab_engine": config.cdm_vocab_engine,
        "vector_store": config.vector_store,
        "embedding_backend_factory": app.adapters.embedding_backend_factory,
        "embedding_model_backend_factory": app.adapters.embedding_model_backend_factory,
        "chat_backend_factory": app.adapters.chat_backend_factory,
    }
    if trusted:
        for field_name, value in host_handles.items():
            assert getattr(context, field_name) is value
        assert context.resolver.resolve_database("cdm_db").name == "cdm_db"
        assert context.resolver.resolve_model("chat_model").name == "chat_model"
    else:
        for field_name in host_handles:
            with pytest.raises(
                GroundworkersError, match=f"{field_name}.*trusted_plugins"
            ):
                getattr(context, field_name, None)
        for resolve, name in (
            (context.resolver.resolve_database, "cdm_db"),
            (context.resolver.resolve_model, "chat_model"),
            (context.resolver.resolve_vector_store, "absent_store"),
        ):
            with pytest.raises(
                GroundworkersError, match=f"{name}.*outside the plugin's config"
            ):
                resolve(name)


def test_unknown_trusted_plugin_is_reported_without_stopping_startup(
    monkeypatch, caplog
):
    monkeypatch.setattr("groundworkers.app.discover_plugins", lambda: ([], {}))
    config = build_app_config_from_stack(
        build_cdm_stack(groundworkers={"trusted_plugins": ["not_installed"]})
    )
    server = create_server(config)

    assert "knowledge_catalogue" in server.list_tools()
    assert "Plugin 'not_installed' is listed in trusted_plugins" in caplog.text
    assert server.call("system_status")["components"]["plugins"]["issues"] == {
        "not_installed": "listed in trusted_plugins but not installed"
    }


def test_restricted_plugin_cannot_grant_itself_trust(monkeypatch, caplog):
    class EnginePlugin(FakePlugin):
        def build(self, context, config):
            return context.cdm_engine

    monkeypatch.setattr(
        "groundworkers.app.discover_plugins", lambda: ([EnginePlugin()], {})
    )
    stack = build_cdm_stack()
    stack.tools["fake_plugin"] = {"trusted_plugins": ["fake_plugin"]}
    config = build_app_config_from_stack(stack)
    server = create_server(config)

    assert "knowledge_catalogue" in server.list_tools()
    assert "fake_plugin_greet" not in server.list_tools()
    assert "cannot access 'cdm_engine' in a restricted context" in caplog.text
    assert "Add the plugin to trusted_plugins in [tools.groundworkers]" in caplog.text
    plugins = server.call("system_status")["components"]["plugins"]
    assert plugins["tiers"] == {"fake_plugin": "restricted"}
    assert plugins["issues"] == {"fake_plugin": "needs trusted_plugins (cdm_engine)"}


def test_restricted_plugin_resource_outside_its_config_is_reported(
    monkeypatch, caplog
):
    class DatabasePlugin(FakePlugin):
        def build(self, context, config):
            return context.resolver.resolve_database("cdm_db")

    monkeypatch.setattr(
        "groundworkers.app.discover_plugins", lambda: ([DatabasePlugin()], {})
    )
    config = build_app_config_from_stack(build_cdm_stack())
    server = create_server(config)

    assert "fake_plugin_greet" not in server.list_tools()
    assert (
        "Resource 'cdm_db' is outside the plugin's config. Name it in "
        "[tools.fake_plugin] or add the plugin to trusted_plugins" in caplog.text
    )
    plugins = server.call("system_status")["components"]["plugins"]
    assert plugins["issues"] == {
        "fake_plugin": "resource outside plugin config (cdm_db)"
    }


def test_build_application_uses_config_defaults_when_no_section_present(
    tmp_path: Path, installed_fake_plugin
) -> None:
    """A package's own fields may all have usable defaults, so an absent
    [tools.fake_plugin] section is not itself a reason to skip -- same as
    GroundworkersConfig resolving fine with no [tools.groundworkers] at all."""
    config = build_app_config_from_stack(_embedding_stack(tmp_path))  # no section
    app = build_application(config)
    state = cast(dict, app.plugins["fake_plugin"])
    assert state["greeting"] == "hello"


def test_build_application_honors_an_explicit_config_value(
    tmp_path: Path, installed_fake_plugin
) -> None:
    config = build_app_config_from_stack(
        _embedding_stack(tmp_path, {"greeting": "hi there"})
    )
    app = build_application(config)
    state = cast(dict, app.plugins["fake_plugin"])
    assert state["greeting"] == "hi there"
    # Default path: reuses the core vector store, no second one is resolved.
    assert state["vector_store"] is config.vector_store


def test_system_status_reports_build_duration_for_success_none_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DurationPlugin:
        config_cls = None

        def __init__(self, name: str, result: object = object(), *, fail: bool = False):
            self.name = name
            self.result = result
            self.fail = fail

        def build(self, context, config):
            if self.fail:
                raise RuntimeError("expected test failure")
            return self.result

        def register(self, server, state) -> None:
            pass

    plugins = (
        DurationPlugin("built"),
        DurationPlugin("empty", None),
        DurationPlugin("failed", fail=True),
    )
    monkeypatch.setattr(
        "groundworkers.plugins.entry_points",
        lambda **_kwargs: tuple(
            FakeEntryPoint(plugin.name, plugin) for plugin in plugins
        ),
    )
    timestamps = iter((1.0, 1.126, 2.0, 2.004, 3.0, 3.999))
    monkeypatch.setattr("groundworkers.app.perf_counter", lambda: next(timestamps))

    config = build_app_config_from_stack(build_cdm_stack())
    app = build_application(config)
    status = create_server(config, app).call("system_status")["components"]["plugins"]

    assert status["loaded"] == ["built"]
    assert status["issues"] == {
        "empty": "plugin prerequisites are unavailable",
        "failed": "plugin build failed (RuntimeError)",
    }
    assert status["build_seconds"] == {
        "built": 0.13,
        "empty": 0.0,
        "failed": 1.0,
    }


def test_build_application_skips_a_plugin_with_an_invalid_config_value(
    tmp_path: Path, installed_fake_plugin
) -> None:
    """A field failing its own pydantic constraint is a validation error,
    which PackageConfigBase.validate_candidate raises as ConfigurationError --
    confirm the host treats that the same as "not configured" (skip, log,
    keep starting up) rather than a fatal error."""
    config = build_app_config_from_stack(_embedding_stack(tmp_path, {"retries": -1}))
    app = build_application(config)
    assert "fake_plugin" not in app.plugins
    assert app.plugin_issues["fake_plugin"].startswith("invalid configuration")


def test_build_application_skips_plugin_when_prerequisite_backend_is_absent(
    installed_fake_plugin,
) -> None:
    """A CDM-only stack has no vector store; build() opts out on its own
    terms, the same way a core service does when its adapter is unavailable."""
    config = build_app_config_from_stack(
        build_cdm_stack(groundworkers={"trusted_plugins": ["fake_plugin"]})
    )
    app = build_application(config)
    assert "fake_plugin" not in app.plugins
    assert app.plugin_issues == {"fake_plugin": "plugin prerequisites are unavailable"}


def test_create_server_registers_plugin_tools(
    tmp_path: Path, installed_fake_plugin
) -> None:
    config = build_app_config_from_stack(_embedding_stack(tmp_path, {"greeting": "hi"}))
    server = create_server(config)
    assert "fake_plugin_greet" in server.list_tools()
    assert server.call("fake_plugin_greet") == {"greeting": "hi"}
    assert server.call("fake_plugin_fail") == {
        "error": True,
        "code": "NOT_FOUND",
        "message": "nothing here",
        "retryable": False,
    }


def test_create_server_skips_registration_when_build_returns_none(
    installed_fake_plugin,
) -> None:
    config = build_app_config_from_stack(
        build_cdm_stack(groundworkers={"trusted_plugins": ["fake_plugin"]})
    )
    server = create_server(config)
    assert "fake_plugin_greet" not in server.list_tools()


def test_describe_reports_loaded_plugin_names(
    tmp_path: Path, installed_fake_plugin
) -> None:
    config = build_app_config_from_stack(_embedding_stack(tmp_path))
    app = build_application(config)
    assert sorted(app.plugins) == ["fake_plugin"]


def test_plugin_identities_must_match_their_config() -> None:
    mismatched = FakePlugin()
    mismatched.name = "different_name"
    with pytest.raises(ValueError, match="names must match"):
        validate_plugin_identities([mismatched])


def test_supported_plugin_imports_reexport_the_host_objects() -> None:
    from groundworkers import plugins
    from groundworkers.base.errors import embedding_store_error
    from groundworkers.base.server import PromptArgument
    from groundworkers.bootstrap import build_app_config

    assert plugins.GroundworkersError is GroundworkersError
    assert plugins.embedding_store_error is embedding_store_error
    assert plugins.PromptArgument is PromptArgument
    assert plugins.build_app_config is build_app_config


def test_plugin_maintenance_imports_reexport_the_setup_commands() -> None:
    pytest.importorskip("groundskeeping")
    from groundworkers.application.setup import maintenance_runs
    from groundworkers.plugins import Command, CommandPlan, CommandStep

    assert Command is maintenance_runs.Command
    assert CommandPlan is maintenance_runs.CommandPlan
    assert CommandStep is maintenance_runs.CommandStep


def test_optional_readiness_contract_is_headless_and_transport_stable(
    tmp_path: Path,
) -> None:
    config = build_app_config_from_stack(_embedding_stack(tmp_path))

    report = verify_plugin_readiness(config, FakeReadinessPlugin())

    assert report.as_dict() == {
        "state": "ready",
        "configured": True,
        "ready": True,
        "summary": "Fake plugin is ready.",
        "fields": [
            {
                "key": "vector_store",
                "label": "Vector store",
                "value": "Available",
                "state": "ready",
                "detail": "The shared vector store is available.",
            }
        ],
    }
    assert PluginReadinessResult.__module__ == "groundworkers.plugins"


def test_optional_plugin_linter_is_discovered_and_returns_stable_report() -> None:
    plugin = FakeLinterPlugin()

    report = lint_plugin_config(plugin, FakePluginConfig())

    assert isinstance(plugin, GroundworkersPluginLinter)
    assert report is not None
    assert report.as_dict() == {
        "plugin": "fake_plugin",
        "valid": True,
        "diagnostics": [
            {
                "code": "fake.setting.warning",
                "severity": "warning",
                "message": "The setting is unusual.",
                "path": "tools.fake_plugin.greeting",
            }
        ],
    }


def test_linter_dispatch_skips_plugins_without_the_optional_protocol() -> None:
    assert lint_plugin_config(FakePlugin(), FakePluginConfig()) is None


@pytest.mark.parametrize(
    ("plugin", "code"),
    [
        (FailingLinterPlugin(), "plugin_linter.failed"),
        (InvalidReportLinterPlugin(), "plugin_linter.invalid_report"),
        (MalformedReportLinterPlugin(), "plugin_linter.invalid_report"),
    ],
)
def test_linter_dispatch_returns_safe_error_for_broken_plugin(
    plugin: FakePlugin, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    report = lint_plugin_config(plugin, FakePluginConfig())

    assert report is not None
    assert not report.valid
    assert report.diagnostics[0].code == code
    assert "secret-token" not in report.diagnostics[0].message
    assert "secret-token" not in caplog.text


def test_readiness_reports_unconfigured_when_plugin_cannot_build() -> None:
    report = verify_plugin_readiness(
        build_app_config_from_stack(
            build_cdm_stack(groundworkers={"trusted_plugins": ["fake_plugin"]})
        ),
        FakeReadinessPlugin(),
    )

    assert report.state is PluginReadinessState.UNCONFIGURED
    assert not report.configured
    assert not report.ready
    assert "prerequisites" in report.summary


def test_plugin_build_failure_names_the_exception_chain_without_its_text() -> None:
    from groundworkers.app import _short_reason

    class ConnectionTimeout(Exception):
        pass

    try:
        try:
            raise ConnectionTimeout("password=secret-token-must-not-be-logged")
        except ConnectionTimeout as inner:
            raise RuntimeError("wrapped secret-token-must-not-be-logged") from inner
    except RuntimeError as exc:
        reason = _short_reason(exc)

    assert reason == "RuntimeError caused by ConnectionTimeout"
