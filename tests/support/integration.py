"""Shared integration adapter setup for pytest fixtures and local commands."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, NoReturn

from groundworkers.app import build_adapters
from groundworkers.bootstrap import build_app_config

FailureCallback = Callable[[str, Exception | None], NoReturn]


def load_graph_adapter(failure: FailureCallback | None = None) -> Any:
    """Build an available OMOP graph adapter, raising ordinary errors by default."""
    fail = failure or _raise_failure
    try:
        import omop_graph  # noqa: F401
    except ImportError:
        fail(
            "omop_graph is not installed in this environment",
            RuntimeError("required graph integration needs omop-graph installed"),
        )

    config_path = os.getenv("GROUNDWORKERS_CONFIG_PATH") or os.getenv(
        "GROUNDWORKERS_CONFIG"
    )
    if config_path is None:
        message = (
            "an explicit integration config path is required; set "
            "GROUNDWORKERS_CONFIG_PATH"
        )
        fail(message, RuntimeError(message))

    try:
        config = build_app_config(config_path=config_path)
    except (FileNotFoundError, ValueError) as exc:
        fail(f"shared stack config is unavailable: {exc}", exc)

    adapter = build_adapters(config).omop_graph
    if adapter is None:
        fail("omop_graph adapter was not built", None)
    if not adapter.is_available():
        fail("omop_graph backend is not available in this environment", None)
    adapter._integration_vocab_engine = config.cdm_vocab_engine
    return adapter


def _raise_failure(message: str, error: Exception | None = None) -> NoReturn:
    if error is not None:
        raise RuntimeError(message) from error
    raise RuntimeError(message)
