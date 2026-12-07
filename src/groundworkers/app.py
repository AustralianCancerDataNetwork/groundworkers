from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any

from oa_configurator import ConfigurationError, Resolver

from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.adapters.llm import LLMAdapter
from groundworkers.adapters.omop_emb import OmopEmbAdapter
from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.base.lazy import LazyValue
from groundworkers.config import AppConfig
from groundworkers.plugins import (
    GroundworkersPlugin,
    GroundworkersPluginReadiness,
    MappingContext,
    PluginConfigResolver,
    PluginContext,
    PluginReadinessResult,
    PluginReadinessState,
    PluginResourceOutOfScope,
    PluginTrustRequired,
    RestrictedPluginContext,
    discover_plugins,
)
from groundworkers.services import (
    ConceptGroundingService,
    DomainService,
    GraphService,
    MappingService,
    TextService,
    VocabService,
)
from groundworkers.services.answer_grounding import AnswerGrounding
from groundworkers.services.knowledge import KnowledgeCatalogue, KnowledgePackReader
from groundworkers.services.source_planning import (
    AssistedColumnRoleClassifier,
    SourcePlanningService,
)

if TYPE_CHECKING:
    from omop_emb.backends import EmbeddingStoreReader
    from omop_llm import ModelBackend

logger = logging.getLogger(__name__)


@dataclass
class Adapters:
    cdm: CDMAdapter | None = None
    omop_graph: OmopGraphAdapter | None = None
    omop_emb: OmopEmbAdapter | None = None
    llm: LLMAdapter | None = None
    embedding_configuration_detail: str | None = None
    # Shared, lazily-built closures also exposed via PluginContext (see
    # _build_plugin_context) so a plugin reuses the one backend connection
    # instead of opening a second one. None when the corresponding backend
    # is unconfigured, same gating as the adapters above.
    embedding_backend_factory: Callable[[], Any] | None = field(
        default=None, repr=False
    )
    embedding_model_backend_factory: Callable[[], Any] | None = field(
        default=None, repr=False
    )
    chat_backend_factory: Callable[[], Any] | None = field(default=None, repr=False)


@dataclass
class Services:
    vocab: VocabService | None = None
    graph: GraphService | None = None
    grounding: ConceptGroundingService | None = None
    mapping: MappingService | None = None
    text: TextService | None = None
    source_planning: SourcePlanningService | None = None
    domain: DomainService | None = None
    knowledge: KnowledgeCatalogue | None = None


@dataclass
class GroundworkersApp:
    config: AppConfig
    adapters: Adapters
    services: Services
    plugins: dict[str, object] = field(default_factory=dict)
    plugin_definitions: tuple[GroundworkersPlugin, ...] = ()
    plugin_issues: dict[str, str] = field(default_factory=dict)
    plugin_build_seconds: dict[str, float] = field(default_factory=dict)

    @property
    def plugin_tiers(self) -> dict[str, str]:
        trusted = self.config.groundworkers.trusted_plugins
        return {
            plugin.name: "trusted" if plugin.name in trusted else "restricted"
            for plugin in self.plugin_definitions
        }


def build_adapters(
    config: AppConfig, *, resources: ExitStack | None = None
) -> Adapters:
    """Build shared adapters; a scoped owner can release their lazy store reader."""
    adapters = Adapters()
    adapters.cdm = CDMAdapter(
        config.cdm_engine,
        vocab_engine=config.cdm_vocab_engine,
        session_factory=config.cdm_session_factory,
    )

    resolved_store = config.vector_store
    resolved_model = config.embedding_model
    def build_embedding_backend() -> EmbeddingStoreReader:
        if resolved_store is None:
            raise RuntimeError("No vector store is configured.")
        from omop_emb.backends import open_vector_store_reader

        backend = open_vector_store_reader(resolved_store)
        if resources is not None:
            resources.callback(backend.close)
        return backend

    def build_embedding_model() -> ModelBackend:
        if resolved_model is None:
            raise RuntimeError("No embedding model is configured for Groundworkers.")
        from omop_llm import build_model_backend_from_resolved

        return build_model_backend_from_resolved(resolved_model)

    get_embedding_backend = LazyValue(build_embedding_backend).get
    get_model_backend = LazyValue(build_embedding_model).get

    if resolved_store is not None:
        configuration_detail = None
        if resolved_model is None:
            configuration_detail = (
                "The vector store is configured without an embedding model. "
                "Stored-vector operations remain available; live query encoding is disabled."
            )
        adapters.omop_emb = OmopEmbAdapter(
            backend_factory=get_embedding_backend,
            backend_type=resolved_store.backend_type,
            default_model_name=(resolved_model.model if resolved_model else None),
            model_backend_factory=(get_model_backend if resolved_model else None),
            cdm_session_factory=config.cdm_session_factory,
            faiss_cache_dir=resolved_store.faiss_cache_dir,
            configuration_detail=configuration_detail,
        )
        adapters.embedding_configuration_detail = configuration_detail
        adapters.embedding_backend_factory = get_embedding_backend
    elif resolved_model is not None:
        adapters.embedding_configuration_detail = (
            "The embedding model is configured without a vector store. "
            "Configure groundworkers.vector_store_name to enable embedding operations."
        )

    if resolved_model is not None:
        adapters.embedding_model_backend_factory = get_model_backend

    # Graph and lexical services use the resolved CDM database directly. A CDM
    # configuration is therefore sufficient; no separate graph section is needed.
    complete_embedding = resolved_store is not None and resolved_model is not None
    adapters.omop_graph = OmopGraphAdapter(
        engine=config.cdm_engine,
        cdm_session_factory=config.cdm_session_factory,
        embedding_backend_factory=(
            get_embedding_backend if complete_embedding else None
        ),
        resolved_embedding_model=(resolved_model if complete_embedding else None),
        # Supplies the read-only query encoder the write=False graph cannot build
        # for itself. Shares the one ModelBackend with the embedding adapter.
        model_backend_factory=(get_model_backend if complete_embedding else None),
        faiss_cache_dir=(
            resolved_store.faiss_cache_dir
            if resolved_store is not None and resolved_model is not None
            else None
        ),
    )

    resolved_llm_model = config.llm_model
    if resolved_llm_model is not None:
        def build_chat_backend() -> ModelBackend:
            from omop_llm import build_model_backend_from_resolved

            return build_model_backend_from_resolved(resolved_llm_model)

        adapters.llm = LLMAdapter(backend_factory=build_chat_backend)
        adapters.chat_backend_factory = adapters.llm.backend

    return adapters


def build_services(config: AppConfig, adapters: Adapters) -> Services:
    services = Services(knowledge=KnowledgeCatalogue.with_bundled(config.knowledge_roots))
    assisted_classifier = None
    if (
        adapters.llm is not None
        and config.groundworkers.source_planning_llm_assisted_enabled
    ):
        assisted_classifier = AssistedColumnRoleClassifier(adapters.llm)
    services.source_planning = SourcePlanningService(
        assisted_classifier=assisted_classifier
    )
    if adapters.cdm is not None:
        services.vocab = VocabService(adapters.cdm)
    if adapters.omop_graph is not None:
        # cdm is optional; only the classified-edge traversals
        # (concept_associations / concept_extended_inheritance) require it.
        services.graph = GraphService(adapters.omop_graph, adapters.cdm)
        services.grounding = ConceptGroundingService(
            services.graph,
            answers=(
                AnswerGrounding(services.vocab, adapters.omop_emb)
                if services.vocab is not None
                else None
            ),
            min_fulltext_overlap=config.groundworkers.grounding_min_fulltext_overlap,
            max_depth=config.groundworkers.grounding_max_depth,
        )
    if services.vocab is not None:
        services.mapping = MappingService(
            services.vocab,
            graph_service=services.graph,
            emb_adapter=adapters.omop_emb,
            grounding_service=services.grounding,
        )
    if adapters.llm is not None:
        services.text = TextService(adapters.llm)
        services.domain = DomainService(adapters.llm)
    return services


def build_mapping_context(
    config: AppConfig,
    *,
    adapters: Adapters | None = None,
    services: Services | None = None,
) -> MappingContext:
    """Build the mapping capabilities shared by hosted and standalone plugins."""

    shared_adapters = adapters or build_adapters(config)
    shared_services = services or build_services(config, shared_adapters)
    return MappingContext(
        mapping_service=shared_services.mapping,
        grounding_service=shared_services.grounding,
    )


def _build_plugin_context(
    config: AppConfig,
    adapters: Adapters,
    services: Services,
    plugin_name: str,
) -> PluginContext:
    """Build one plugin's context using the shared adapters and services."""

    mapping_context = build_mapping_context(
        config, adapters=adapters, services=services
    )
    knowledge_packs = (
        KnowledgePackReader(services.knowledge)
        if services.knowledge is not None
        else None
    )
    stack = config.stack
    resolver = Resolver(stack)
    if plugin_name not in config.groundworkers.trusted_plugins:
        configured_names = (
            stack.databases.keys() | stack.models.keys() | stack.vector_stores.keys()
        )
        allowed_names = frozenset(
            value
            for value in stack.tools.get(plugin_name, {}).values()
            if isinstance(value, str) and value in configured_names
        )
        return RestrictedPluginContext(
            resolver=PluginConfigResolver(
                resolver, allowed_names, _plugin_name=plugin_name
            ),
            mapping_context=mapping_context,
            knowledge_packs=knowledge_packs,
            plugin_name=plugin_name,
        )
    return PluginContext(
        resolver=PluginConfigResolver(resolver),
        mapping_context=mapping_context,
        knowledge_packs=knowledge_packs,
        plugin_name=plugin_name,
        cdm_database=config.cdm_database,
        cdm_engine=config.cdm_engine,
        cdm_session_factory=config.cdm_session_factory,
        cdm_vocab_engine=config.cdm_vocab_engine,
        vector_store=config.vector_store,
        embedding_backend_factory=adapters.embedding_backend_factory,
        embedding_model_backend_factory=adapters.embedding_model_backend_factory,
        chat_backend_factory=adapters.chat_backend_factory,
    )


def _build_plugins(
    config: AppConfig,
    adapters: Adapters,
    services: Services,
    plugin_definitions: tuple[GroundworkersPlugin, ...],
) -> tuple[dict[str, object], dict[str, str], dict[str, float]]:
    """Resolve each installed plugin's own config and build its state.

    A plugin with no `config_cls` gets `config=None`. Invalid configuration
    and failed plugin builds are recorded as startup issues.
    """

    plugins: dict[str, object] = {}
    issues: dict[str, str] = {}
    build_seconds: dict[str, float] = {}
    for plugin in plugin_definitions:
        started_at = perf_counter()
        state, issue = _build_plugin(config, adapters, services, plugin)
        build_seconds[plugin.name] = perf_counter() - started_at
        if state is not None:
            plugins[plugin.name] = state
        else:
            issues[plugin.name] = issue or "plugin prerequisites are unavailable"
    return plugins, issues, build_seconds


def _build_plugin(
    config: AppConfig,
    adapters: Adapters,
    services: Services,
    plugin: GroundworkersPlugin,
) -> tuple[object | None, str | None]:
    plugin_config = None
    if plugin.config_cls is not None:
        try:
            plugin_config = plugin.config_cls.validate_candidate(config.stack)
        except ConfigurationError as exc:
            logger.info(
                "Plugin %s config not present or invalid, skipping: %s",
                plugin.name,
                exc,
            )
            return None, f"invalid configuration ({type(exc).__name__})"
    try:
        context = _build_plugin_context(config, adapters, services, plugin.name)
        state = plugin.build(context, plugin_config)
    except Exception as exc:
        logger.exception("Groundworkers plugin %s failed to build.", plugin.name)
        if isinstance(exc, PluginTrustRequired):
            return None, f"needs trusted_plugins ({exc.field_name})"
        if isinstance(exc, PluginResourceOutOfScope):
            return None, f"resource outside plugin config ({exc.resource_name})"
        return None, f"plugin build failed ({_short_reason(exc)})"
    if state is None:
        return None, "plugin prerequisites are unavailable"
    return state, None


def _short_reason(exc: BaseException) -> str:
    """Name the exception chain behind a plugin failure, outermost first.

    Only type names are reported: plugin exception text can carry secrets.
    """

    names: list[str] = []
    current: BaseException | None = exc
    while current is not None and len(names) < 4:
        if type(current).__name__ not in names:
            names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return " caused by ".join(names)


def verify_plugin_readiness(
    config: AppConfig,
    plugin: GroundworkersPlugin,
) -> PluginReadinessResult:
    """Build and run one plugin's optional read-only readiness check.

    This is deliberately a headless host operation. TUI code may render its
    result, while MCP tools can return the same contract directly.
    """

    if not isinstance(plugin, GroundworkersPluginReadiness):
        return PluginReadinessResult(
            state=PluginReadinessState.UNCONFIGURED,
            configured=False,
            summary="This plugin does not expose readiness verification.",
        )
    with ExitStack() as resources:
        adapters = build_adapters(config, resources=resources)
        services = build_services(config, adapters)
        state, issue = _build_plugin(config, adapters, services, plugin)
        if state is None:
            return PluginReadinessResult(
                state=PluginReadinessState.UNCONFIGURED,
                configured=False,
                summary=(
                    "Plugin configuration or prerequisites are unavailable. "
                    f"Host detail: {issue or 'unknown issue'}."
                ),
            )
        try:
            return plugin.verify_readiness(state)
        except Exception:
            logger.exception(
                "Groundworkers plugin %s readiness check failed.", plugin.name
            )
            return PluginReadinessResult(
                state=PluginReadinessState.ERROR,
                summary="Plugin verification failed unexpectedly; review the host logs.",
            )


def load_plugin_readiness(
    config_path: str,
    plugin: GroundworkersPlugin,
) -> PluginReadinessResult:
    """Load current configuration and verify one plugin without TUI coupling."""

    from groundworkers.bootstrap import build_app_config

    try:
        config = build_app_config(config_path=config_path)
    except Exception:
        logger.info(
            "Could not load configuration while verifying plugin %s.",
            plugin.name,
            exc_info=True,
        )
        return PluginReadinessResult(
            state=PluginReadinessState.UNCONFIGURED,
            configured=False,
            summary=(
                "Create or repair the base Groundworkers configuration, then "
                "configure this plugin."
            ),
        )
    try:
        return verify_plugin_readiness(config, plugin)
    finally:
        config.cdm_engine.dispose()
        if config.cdm_vocab_engine is not config.cdm_engine:
            config.cdm_vocab_engine.dispose()


def build_application(config: AppConfig) -> GroundworkersApp:
    adapters = build_adapters(config)
    services = build_services(config, adapters)
    discovered, discovery_issues = discover_plugins()
    plugin_definitions = tuple(discovered)
    plugins, plugin_issues, plugin_build_seconds = _build_plugins(
        config, adapters, services, plugin_definitions
    )
    known_names = {plugin.name for plugin in discovered} | discovery_issues.keys()
    for name in sorted(set(config.groundworkers.trusted_plugins) - known_names):
        logger.warning(
            "Plugin %r is listed in trusted_plugins and is not installed.", name
        )
        plugin_issues[name] = "listed in trusted_plugins but not installed"
    return GroundworkersApp(
        config=config,
        adapters=adapters,
        services=services,
        plugins=plugins,
        plugin_definitions=plugin_definitions,
        plugin_issues={**discovery_issues, **plugin_issues},
        plugin_build_seconds=plugin_build_seconds,
    )
