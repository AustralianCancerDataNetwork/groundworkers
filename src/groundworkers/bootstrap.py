from __future__ import annotations

from pathlib import Path

from oa_configurator import (  # type: ignore[import-untyped]
    ConfigurationError,
    ResolvedCDMDatabase,
    Resolver,
    Role,
    StackConfig,
    load_stack_config,
)
from omop_alchemy.cross_database import cdm_sessionmaker
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from groundworkers.base.database import (
    _configure_postgres_session,
    create_runtime_cdm_engines,
    validate_duckdb_embedding_file,
)
from groundworkers.config import (
    AppConfig,
    GroundworkersConfig,
)


class DatabaseUnavailableError(ConfigurationError):
    """A valid stack whose configured CDM endpoints cannot be initialized."""


def build_app_config(*, config_path: str | Path | None = None) -> AppConfig:
    """Resolve the stack configuration into Groundworkers' runtime view."""

    stack = load_stack_config(config_path)
    return build_app_config_from_stack(stack)


def build_app_config_from_stack(stack: StackConfig) -> AppConfig:
    """Resolve a supplied stack without constructing embedding runtime objects."""

    groundworkers = GroundworkersConfig.validate_candidate(stack)
    resolver = Resolver(stack)
    cdm_database = resolver.resolve_database(groundworkers.cdm_db)
    if not isinstance(cdm_database, ResolvedCDMDatabase):
        raise TypeError(
            f"Groundworkers cdm_db {groundworkers.cdm_db!r} must reference a CDM database."
        )
    embedding_model = (
        resolver.resolve_model(groundworkers.embedding_model_name)
        if groundworkers.embedding_model_name is not None
        else None
    )
    llm_model = (
        resolver.resolve_model(groundworkers.llm_model_name)
        if groundworkers.llm_model_name is not None
        else None
    )
    vector_store = (
        resolver.resolve_vector_store(groundworkers.vector_store_name)
        if groundworkers.vector_store_name is not None
        else None
    )
    if vector_store is not None:
        validate_duckdb_embedding_file(vector_store, cdm=cdm_database)

    knowledge_paths = (groundworkers.knowledge_packs_root, *groundworkers.knowledge_packs_roots)
    knowledge_roots = tuple(dict.fromkeys(
        _resolve_path(path, stack.loaded_path) for path in knowledge_paths if path is not None
    ))

    try:
        cdm_engine, cdm_vocab_engine = create_runtime_cdm_engines(cdm_database)
    except Exception as exc:
        if (
            isinstance(exc, OperationalError)
            and cdm_database.connection.dialect_name == "postgresql"
            and _is_connection_unavailable(exc)
        ):
            cdm_engine, cdm_vocab_engine = _create_offline_runtime_cdm_engines(cdm_database)
        else:
            raise _database_unavailable_error(exc, cdm_database) from exc
    cdm_session_factory = cdm_sessionmaker(
        cdm_database,
        primary=cdm_engine,
        vocab=cdm_vocab_engine,
    )
    return AppConfig(
        stack=stack,
        groundworkers=groundworkers,
        cdm_database=cdm_database,
        cdm_engine=cdm_engine,
        cdm_vocab_engine=cdm_vocab_engine,
        cdm_session_factory=cdm_session_factory,
        embedding_model=embedding_model,
        llm_model=llm_model,
        vector_store=vector_store,
        knowledge_roots=knowledge_roots,
    )


def _is_connection_unavailable(exc: OperationalError) -> bool:
    detail = " ".join(str(exc).lower().split())
    return any(
        marker in detail
        for marker in (
            "connection refused",
            "could not connect",
            "connection timed out",
            "timeout expired",
            "network is unreachable",
            "no route to host",
        )
    )


def _create_offline_runtime_cdm_engines(
    resolved: ResolvedCDMDatabase,
) -> tuple[Engine, Engine]:
    """Build PostgreSQL engines when connection-time schema checks cannot run."""
    primary = resolved.connection_for_role(Role.PRIMARY).create_engine()
    vocab_connection = resolved.connection_for_role(Role.VOCAB)
    same_engine = resolved.connection.addresses_same_database_as(
        resolved.vocab_connection
    )
    vocab = primary if same_engine else vocab_connection.create_engine()
    for engine in dict.fromkeys((primary, vocab)):
        if engine.dialect.name == "postgresql":
            event.listen(engine, "connect", _configure_postgres_session)
    schema_map = resolved.configured_internal_schema_translate_map()
    primary = primary.execution_options(schema_translate_map=schema_map)
    vocab = primary if same_engine else vocab.execution_options(
        schema_translate_map=schema_map
    )
    return primary, vocab


def _database_unavailable_error(
    exc: Exception, cdm_database: ResolvedCDMDatabase
) -> DatabaseUnavailableError:
    detail = " ".join(str(exc).splitlines())
    for role in (Role.PRIMARY, Role.VOCAB):
        connection = cdm_database.connection_for_role(role)
        detail = detail.replace(connection.url, connection.safe_url)
    primary = cdm_database.connection_for_role(Role.PRIMARY)
    vocab = cdm_database.connection_for_role(Role.VOCAB)
    endpoints = (
        "the configured CDM database endpoint"
        if primary.url == vocab.url
        else "the primary and vocabulary database endpoints"
    )
    return DatabaseUnavailableError(
        f"Could not initialize Groundworkers CDM database {cdm_database.name!r}. "
        f"Check {endpoints}, credentials, configured schemas, and user access. "
        f"({type(exc).__name__}: {detail})"
    )

def _resolve_path(path: str, loaded_path: Path | None) -> Path:
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    if loaded_path is not None:
        return (loaded_path.parent / expanded).resolve()
    return expanded.resolve()
