import os

import pytest

from groundworkers.app import build_adapters
from groundworkers.bootstrap import build_app_config


def _integration_prerequisite_failure(message, error=None):
    if os.getenv("GROUNDWORKERS_REQUIRE_INTEGRATION") == "1":
        if error is not None:
            raise error
        raise AssertionError(message)
    pytest.skip(message)


def _load_graph_adapter():
    try:
        import omop_graph  # noqa: F401
    except ImportError:
        _integration_prerequisite_failure(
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
        _integration_prerequisite_failure(message, RuntimeError(message))
    try:
        config = build_app_config(config_path=config_path)
    except (FileNotFoundError, ValueError) as exc:
        _integration_prerequisite_failure(
            f"shared stack config is unavailable: {exc}", exc
        )
    adapter = build_adapters(config).omop_graph
    if adapter is None:
        _integration_prerequisite_failure("omop_graph adapter was not built")
    if not adapter.is_available():
        _integration_prerequisite_failure(
            "omop_graph backend is not available in this environment"
        )
    adapter._integration_vocab_engine = config.cdm_vocab_engine
    return adapter


def _require_seeded_concepts(adapter, concept_ids):
    missing = [
        concept_id
        for concept_id in concept_ids
        if adapter.get_concept(concept_id) is None
    ]
    if missing:
        raise AssertionError(f"required OMOP fixture concepts are missing: {missing}")


@pytest.fixture
def graph_adapter():
    return _load_graph_adapter()
