"""Contract for external capability plugins.

A plugin is a separate installable package — its own adapter(s), service, and
MCP tools — that registers itself under the ``groundworkers.plugins``
entry-point group and implements :class:`GroundworkersPlugin`. Adding or
removing a plugin package changes nothing in this repository: `app.py` and
`server.py` only depend on the contract in this module, never on any
particular plugin.

See ``docs/development/plugins.md`` for the full design rationale. This
module is the runtime contract that document describes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

from oa_configurator import (  # type: ignore[import-untyped]
    PackageConfigBase,
    ResolvedDatabase,
    ResolvedModel,
    ResolvedVectorStore,
    Resolver,
    Role,
)
from sqlalchemy.engine import Engine

from groundworkers.base.database import same_database_file
from groundworkers.base.effects import AppendDestinationError
from groundworkers.base.errors import GroundworkersError as GroundworkersError
from groundworkers.base.errors import embedding_store_error as embedding_store_error
from groundworkers.base.server import PromptArgument as PromptArgument
from groundworkers.bootstrap import build_app_config as build_app_config
from groundworkers.services.knowledge import KnowledgePackReader

if TYPE_CHECKING:
    from groundskeeping.configurator import (
        ConfigMutationService,
        ConfigWorkflowSpec,
        MutationOperation,
    )

    from groundworkers.application.setup.maintenance_runs import Command as Command
    from groundworkers.application.setup.maintenance_runs import (
        CommandPlan as CommandPlan,
    )
    from groundworkers.application.setup.maintenance_runs import (
        CommandStep as CommandStep,
    )
    from groundworkers.config import AppConfig
    from groundworkers.services.grounding import ConceptGroundingService
    from groundworkers.services.mapping import MappingService

logger = logging.getLogger(__name__)


def resolve_append_database(config: AppConfig, name: str) -> ResolvedDatabase:
    """Resolve a plugin write destination and reject overlap with host storage."""
    target = Resolver(config.stack).resolve_database(name)
    dialect = target.connection.dialect_name
    if dialect not in {"postgresql", "sqlite"}:
        raise AppendDestinationError("Append tool destinations must use PostgreSQL or SQLite.")
    if (
        dialect == "sqlite"
        and config.stack.connections[target.connection.name].database_name == ":memory:"
    ):
        raise AppendDestinationError("Append tools require a persistent SQLite database file.")
    schema = target.schema_for_role()
    cdm = config.cdm_database
    protected = [(cdm, Role.PRIMARY), (cdm, Role.VOCAB)]
    if config.vector_store is not None:
        protected.append((config.vector_store.database, Role.PRIMARY))
    for database, role in protected:
        connection = database.connection_for_role(role)
        protected_schema = database.schema_for_role(role)
        same_database = target.connection.addresses_same_database_as(connection)
        if dialect == "sqlite" and connection.dialect_name in {"sqlite", "duckdb"}:
            destination = config.stack.connections[target.connection.name].database_name
            host_file = config.stack.connections[connection.name].database_name
            if destination and host_file and ":memory:" not in (destination, host_file):
                same_database = same_database_file(Path(destination), Path(host_file))
        if same_database and (
            schema is None or protected_schema is None or schema == protected_schema
        ):
            raise AppendDestinationError(
                "The plugin write database overlaps a protected host destination."
            )
    return target


def __getattr__(name: str) -> Any:
    # Maintenance commands require the optional setup console dependencies.
    if name in {"Command", "CommandPlan", "CommandStep"}:
        from groundworkers.application.setup import maintenance_runs

        return getattr(maintenance_runs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PLUGIN_SETUP_FIELD_KINDS = frozenset(
    {
        "text",
        "integer",
        "decimal",
        "boolean",
        "choice",
        "existing_path",
        "output_path",
        "secret",
        "multiline",
    }
)


class PluginReadinessState(StrEnum):
    """Stable, presentation-independent readiness states for plugins."""

    UNCONFIGURED = "unconfigured"
    WARNING = "warning"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class PluginReadinessField:
    """One explicitly safe field in a plugin readiness report.

    Plugins must only put operator-safe display text here. In particular, values
    must not contain connection URLs, credentials, or raw exception messages.
    """

    key: str
    label: str
    value: str
    state: PluginReadinessState
    detail: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        """Return the stable transport shape used by status tools."""

        return {
            "key": self.key,
            "label": self.label,
            "value": self.value,
            "state": self.state.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PluginReadinessResult:
    """Read-only plugin verification result shared by headless and UI hosts."""

    state: PluginReadinessState
    summary: str
    fields: tuple[PluginReadinessField, ...] = ()
    configured: bool = True

    @property
    def ready(self) -> bool:
        return self.state is PluginReadinessState.READY

    def as_dict(self) -> dict[str, object]:
        """Return a stable, JSON-compatible readiness response."""

        return {
            "state": self.state.value,
            "configured": self.configured,
            "ready": self.ready,
            "summary": self.summary,
            "fields": [field.as_dict() for field in self.fields],
        }


class PluginLintSeverity(StrEnum):
    """Severity levels for plugin configuration lint findings."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class PluginLintDiagnostic:
    """One actionable, safe-to-display configuration finding."""

    code: str
    severity: PluginLintSeverity
    message: str
    path: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        result = asdict(self)
        result["severity"] = self.severity.value
        return result


@dataclass(frozen=True)
class PluginLintReport:
    """Structured result shared by plugin authors and host front ends."""

    plugin: str
    diagnostics: tuple[PluginLintDiagnostic, ...] = ()

    @property
    def valid(self) -> bool:
        return all(
            item.severity is not PluginLintSeverity.ERROR
            for item in self.diagnostics
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "plugin": self.plugin,
            "valid": self.valid,
            "diagnostics": [item.as_dict() for item in self.diagnostics],
        }


@dataclass(frozen=True)
class PluginSetupArgument:
    """One argument rendered by Groundworkers' generic setup wizard.

    ``kind`` uses the string values of Groundskeeping's ``FieldKind`` without
    making the MCP/runtime plugin contract depend on the optional TUI package.
    """

    key: str
    label: str
    kind: str = "text"
    required: bool = True
    default: object | None = None
    help: str | None = None


@dataclass(frozen=True)
class PluginSetupStep:
    """Declarative, background-capable setup operation owned by a plugin.

    The host owns argument presentation, review, persistence, logs, retry, and
    cancellation. The plugin only translates validated values into a durable
    ``CommandPlan``; it does not get a second CLI or TUI framework.
    """

    key: str
    title: str
    purpose: str
    arguments: tuple[PluginSetupArgument, ...]
    build_plan: Callable[[Mapping[str, object], str], CommandPlan]
    apply_label: str = "Run"


class PluginResourceOutOfScope(GroundworkersError):
    """A restricted plugin resolved a resource its own config does not name."""

    def __init__(self, plugin_name: str | None, resource_name: str) -> None:
        self.resource_name = resource_name
        section = f"[tools.{plugin_name}]" if plugin_name else "its config section"
        super().__init__(
            "INVALID_INPUT",
            f"Resource {resource_name!r} is outside the plugin's config. Name it in "
            f"{section} or add the plugin to trusted_plugins in [tools.groundworkers].",
        )


@dataclass(frozen=True)
class PluginConfigResolver:
    """Resolve named stack resources within the plugin's granted scope."""

    _resolver: Resolver = field(repr=False)
    _allowed_names: frozenset[str] | None = field(default=None, repr=False)
    _plugin_name: str | None = field(default=None, repr=False)

    def _require_allowed_name(self, name: str) -> None:
        if self._allowed_names is not None and name not in self._allowed_names:
            raise PluginResourceOutOfScope(self._plugin_name, name)

    def resolve_database(self, name: str) -> ResolvedDatabase:
        self._require_allowed_name(name)
        return self._resolver.resolve_database(name)

    def resolve_model(self, name: str) -> ResolvedModel:
        self._require_allowed_name(name)
        return self._resolver.resolve_model(name)

    def resolve_vector_store(self, name: str) -> ResolvedVectorStore:
        self._require_allowed_name(name)
        return self._resolver.resolve_vector_store(name)


class MappingContext:
    """Stable, read-only access to Groundworkers' shared mapping services.

    The services are deliberately held behind this host-owned façade. Plugins
    can reuse the configured vocabulary, graph, and mapping orchestration
    without constructing a second adapter or depending on Groundworkers'
    application container. All exposed operations are query-only.
    """

    resolver_identity = "groundworkers-grounding-v1"

    def __init__(
        self,
        *,
        mapping_service: MappingService | None = None,
        grounding_service: ConceptGroundingService | None = None,
    ) -> None:
        self._mapping_service = mapping_service
        self._grounding_service = grounding_service

    @property
    def available(self) -> bool:
        """Whether the host built the candidate-mapping service."""

        return self._mapping_service is not None

    @property
    def grounding_available(self) -> bool:
        """Whether the shared tiered grounding capability is configured."""

        return self._grounding_service is not None

    def _require_mapping_service(self) -> MappingService:
        if self._mapping_service is None:
            raise RuntimeError("Groundworkers mapping service is not configured")
        return self._mapping_service

    def candidate_bundle(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Build a shared candidate/evidence bundle for *query*."""

        return self._require_mapping_service().concept_candidate_bundle(query, **kwargs)

    async def async_candidate_bundle(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Build a candidate bundle using the service's async retrieval path."""

        return await self._require_mapping_service().async_concept_candidate_bundle(
            query, **kwargs
        )

    def concept_mapping_context(self, concept_id: int, **kwargs: Any) -> dict[str, Any]:
        """Build the shared context packet for one known OMOP concept."""

        return self._require_mapping_service().concept_mapping_context(
            concept_id, **kwargs
        )

    def concept_shared_standard_ancestor(
        self,
        concept_ids: list[int],
        *,
        max_depth: int = 5,
        concept_class_ids: list[str] | None = None,
        vocabulary_ids: list[str] | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Find a nearest common standard ancestor within optional constraints."""
        return self._require_mapping_service().concept_shared_standard_ancestor(
            concept_ids,
            max_depth=max_depth,
            concept_class_ids=concept_class_ids,
            vocabulary_ids=vocabulary_ids,
            limit=limit,
            offset=offset,
        )

    def concept_relationship_neighborhood(
        self,
        concept_ids: list[int],
        *,
        relationship_ids: list[str],
        max_depth: int = 3,
        max_nodes: int = 200,
    ) -> dict[str, Any]:
        """Traverse selected active vocabulary relationships read-only."""

        return self._require_mapping_service().concept_relationship_neighborhood(
            concept_ids,
            relationship_ids=relationship_ids,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )

    def ground(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Resolve text through Groundworkers' shared tiered grounding policy."""

        if self._grounding_service is None:
            raise RuntimeError("Groundworkers grounding service is not configured")
        return self._grounding_service.ground(query, **kwargs)


@dataclass(frozen=True)
class PluginContext:
    """Resolved handles supplied by the host or by a standalone caller."""

    resolver: PluginConfigResolver
    cdm_database: ResolvedDatabase | None
    cdm_engine: Engine | None
    vector_store: ResolvedVectorStore | None
    embedding_backend_factory: Callable[[], Any] | None
    embedding_model_backend_factory: Callable[[], Any] | None
    chat_backend_factory: Callable[[], Any] | None
    mapping_context: MappingContext | None = None
    cdm_session_factory: Callable[[], Any] | None = None
    cdm_vocab_engine: Engine | None = None
    knowledge_packs: KnowledgePackReader | None = None
    plugin_name: str | None = field(default=None, kw_only=True)


_TRUSTED_CONTEXT_FIELDS = frozenset(
    {
        "cdm_database",
        "cdm_engine",
        "cdm_session_factory",
        "cdm_vocab_engine",
        "vector_store",
        "embedding_backend_factory",
        "embedding_model_backend_factory",
        "chat_backend_factory",
    }
)


class PluginTrustRequired(GroundworkersError):
    """A plugin accessed a context field that requires operator trust."""

    def __init__(self, plugin_name: str | None, field_name: str) -> None:
        if field_name not in _TRUSTED_CONTEXT_FIELDS:
            raise ValueError("Expected a trusted plugin context field")
        self.field_name = field_name
        super().__init__(
            "INVALID_INPUT",
            f"Plugin {plugin_name!r} cannot access {field_name!r} in a restricted "
            "context. Add the plugin to trusted_plugins in [tools.groundworkers].",
        )


class RestrictedPluginContext(PluginContext):
    """Host context limited to the mapping façade, pack reader, and resolver."""

    def __init__(
        self,
        *,
        plugin_name: str,
        resolver: PluginConfigResolver,
        mapping_context: MappingContext,
        knowledge_packs: KnowledgePackReader | None,
    ) -> None:
        super().__init__(
            resolver=resolver,
            cdm_database=None,
            cdm_engine=None,
            vector_store=None,
            embedding_backend_factory=None,
            embedding_model_backend_factory=None,
            chat_backend_factory=None,
            mapping_context=mapping_context,
            knowledge_packs=knowledge_packs,
            plugin_name=plugin_name,
        )

    __repr__ = object.__repr__
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __getattribute__(self, name: str) -> Any:
        if name in _TRUSTED_CONTEXT_FIELDS:
            raise PluginTrustRequired(self.plugin_name, name)
        return super().__getattribute__(name)


class GroundworkersPlugin(Protocol):
    """What a plugin package implements.

    `ep.load()` (see :func:`discover_plugins`) should resolve to a
    ready-to-use instance of this protocol — a module-level singleton is the
    simplest shape — not a class needing construction.
    """

    name: str
    config_cls: ClassVar[type[PackageConfigBase] | None]

    def build(
        self, context: PluginContext, config: PackageConfigBase | None
    ) -> object | None:
        """Construct this plugin's adapter(s) + service.

        `config` is this plugin's own validated config, resolved even when
        `[tools.<name>]` is entirely absent (fields fall back to their own
        defaults, the same way `GroundworkersConfig` resolves fine with no
        `[tools.groundworkers]` section at all). It is `None` only when
        `config_cls` is `None`, or when an explicitly-set field failed
        validation and the host treated that the same as an unavailable
        optional backend. Return `None` when a required prerequisite is
        absent; `register` is never called in that case.
        """
        ...

    def register(self, server: Any, state: object) -> None:
        """Register this plugin's MCP tools/resources against `state`.

        No `try/except` needed here: `GroundworkersMCPServer.tool()` already
        catches `GroundworkersError`, converts a bare `ValueError` to
        `INVALID_INPUT`, and converts anything else to a logged
        `INTERNAL_ERROR` — the same guard every core tool gets.
        """
        ...


@runtime_checkable
class GroundworkersPluginConfigUI(Protocol):
    """Optional custom TUI workflow for plugins that exceed generic Tier A."""

    def tui_workflow(
        self, operation: MutationOperation
    ) -> tuple[ConfigWorkflowSpec, ConfigMutationService] | None:
        """Return a custom workflow/provider pair, or defer to generic Tier A."""
        ...


@runtime_checkable
class GroundworkersPluginSetup(Protocol):
    """Optional setup operations exposed in the host setup console."""

    setup_steps: ClassVar[tuple[PluginSetupStep, ...]]


@runtime_checkable
class GroundworkersPluginReadiness(Protocol):
    """Optional read-only verification implemented by a plugin.

    The plugin receives the same state it built for MCP registration and
    returns presentation-independent, explicitly safe display data. This keeps
    the runtime contract free of Groundskeeping and TUI types.
    """

    def verify_readiness(self, state: object) -> PluginReadinessResult:
        """Inspect current dependencies without mutating them."""

        ...


@runtime_checkable
class GroundworkersPluginLinter(Protocol):
    """Optional, side-effect-free validation of plugin configuration."""

    def lint_config(
        self, config: PackageConfigBase | None
    ) -> PluginLintReport:
        """Return findings without building plugin runtime state."""

        ...


def lint_plugin_config(
    plugin: GroundworkersPlugin,
    config: PackageConfigBase | None,
) -> PluginLintReport | None:
    """Call a plugin's optional linter; return ``None`` when unsupported."""

    if not isinstance(plugin, GroundworkersPluginLinter):
        return None
    try:
        report = plugin.lint_config(config)
    except Exception as exc:
        logger.error(
            "Groundworkers plugin %s config lint failed (%s).",
            plugin.name,
            type(exc).__name__,
        )
        return PluginLintReport(
            plugin=plugin.name,
            diagnostics=(
                PluginLintDiagnostic(
                    code="plugin_linter.failed",
                    severity=PluginLintSeverity.ERROR,
                    message="Plugin configuration linting failed; review host logs.",
                ),
            ),
        )
    valid_report = (
        isinstance(report, PluginLintReport)
        and report.plugin == plugin.name
        and isinstance(report.diagnostics, tuple)
        and all(
            isinstance(item, PluginLintDiagnostic)
            and bool(item.code)
            and isinstance(item.severity, PluginLintSeverity)
            and bool(item.message)
            and (item.path is None or isinstance(item.path, str))
            for item in report.diagnostics
        )
    )
    if not valid_report:
        logger.error(
            "Groundworkers plugin %s returned an invalid config lint report.",
            plugin.name,
        )
        return PluginLintReport(
            plugin=plugin.name,
            diagnostics=(
                PluginLintDiagnostic(
                    code="plugin_linter.invalid_report",
                    severity=PluginLintSeverity.ERROR,
                    message="Plugin returned an invalid configuration lint report.",
                ),
            ),
        )
    return report


def discover_plugins() -> tuple[list[GroundworkersPlugin], dict[str, str]]:
    """Load installed plugins and report skipped entry points and names."""

    discovered: list[GroundworkersPlugin] = []
    issues: dict[str, str] = {}
    for entry_point in entry_points(group="groundworkers.plugins"):
        try:
            discovered.append(entry_point.load())
        except Exception:
            issues[entry_point.name] = "plugin import failed"
            logger.exception(
                "Could not load Groundworkers plugin entry point %s; skipping it.",
                entry_point.name,
            )
    plugins, identity_issues = validate_plugin_identities(discovered)
    return plugins, {**issues, **identity_issues}


def validate_plugin_identities(
    plugins: list[GroundworkersPlugin],
) -> tuple[list[GroundworkersPlugin], dict[str, str]]:
    """Skip shared plugin names and validate the remaining setup identities."""

    counts = Counter(plugin.name for plugin in plugins)
    issues = {name: "duplicate plugin name" for name, count in counts.items() if count > 1}
    for name in issues:
        logger.warning("Multiple Groundworkers plugins use the name %r; skipping them.", name)
    unique = [plugin for plugin in plugins if plugin.name not in issues]
    setup_seen: set[str] = set()
    for plugin in unique:
        if not plugin.name:
            raise ValueError("Groundworkers plugin name must not be empty.")
        if plugin.config_cls is not None and plugin.config_cls.tool_name != plugin.name:
            raise ValueError(
                f"Groundworkers plugin {plugin.name!r} uses configuration identity "
                f"{plugin.config_cls.tool_name!r}; the names must match."
            )
        for step in getattr(plugin, "setup_steps", ()):
            if not step.key or step.key in setup_seen:
                raise ValueError(
                    f"Groundworkers setup step {step.key!r} is not unique."
                )
            if not step.key.startswith(f"{plugin.name}_"):
                raise ValueError(
                    f"Groundworkers setup step {step.key!r} must start with "
                    f"the plugin name {plugin.name!r} followed by an underscore."
                )
            argument_keys = [argument.key for argument in step.arguments]
            if len(argument_keys) != len(set(argument_keys)):
                raise ValueError(
                    f"Groundworkers setup step {step.key!r} has duplicate arguments."
                )
            if any(not argument.key for argument in step.arguments):
                raise ValueError(
                    f"Groundworkers setup step {step.key!r} has an argument without a key."
                )
            unsupported_kinds = sorted(
                {
                    argument.kind
                    for argument in step.arguments
                    if argument.kind not in _PLUGIN_SETUP_FIELD_KINDS
                }
            )
            if unsupported_kinds:
                raise ValueError(
                    f"Groundworkers setup step {step.key!r} uses unsupported "
                    f"argument kinds: {unsupported_kinds}."
                )
            setup_seen.add(step.key)
    return unique, issues
