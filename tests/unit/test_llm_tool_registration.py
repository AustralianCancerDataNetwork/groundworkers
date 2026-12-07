from __future__ import annotations

from threading import Event
from typing import Any

from groundworkers.app import build_application
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.server import create_server
from groundworkers.toolsets import Toolset
from tests.support.stack_config import add_chat_model, build_cdm_stack


class FakeLLMAdapter:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def status(self) -> dict[str, Any]:
        return {"available": self.available, "detail": None if self.available else "offline"}

    async def async_status(self) -> dict[str, Any]:
        return self.status()


def _server_with(llm: FakeLLMAdapter):
    stack = build_cdm_stack()
    add_chat_model(stack)
    config = build_app_config_from_stack(stack)
    app = build_application(config)
    app.adapters.llm = llm  # type: ignore[assignment]
    return create_server(config, app)


def _server(available: bool):
    return _server_with(FakeLLMAdapter(available))


def test_llm_tools_register_when_health_check_succeeds():
    server = _server(True)
    names = set(server.list_tools())
    assert {
        "text_normalize", "text_disambiguate", "text_decompose",
        "text_mapping_cleanup", "domain_classify", "source_plan_assisted",
    } <= names


def test_llm_startup_check_releases_its_backend():
    llm = FakeLLMAdapter(True)
    _server_with(llm)
    assert llm.closed


def test_plugin_chat_backend_shares_the_llm_adapter_cache(monkeypatch):
    import omop_llm

    built: list[object] = []

    def build(resolved):
        built.append(object())
        return built[-1]

    monkeypatch.setattr(omop_llm, "build_model_backend_from_resolved", build)
    stack = build_cdm_stack()
    add_chat_model(stack)
    app = build_application(build_app_config_from_stack(stack))
    assert app.adapters.llm is not None
    assert app.adapters.chat_backend_factory is not None
    first = app.adapters.chat_backend_factory()
    assert app.adapters.llm.backend() is first
    app.adapters.llm.close()
    assert app.adapters.chat_backend_factory() is not first
    assert len(built) == 2


def test_llm_tools_hidden_when_no_language_model_is_configured():
    config = build_app_config_from_stack(build_cdm_stack())
    server = create_server(config, build_application(config))
    names = set(server.list_tools())
    assert "source_plan" in names
    assert not {"source_plan_assisted", "text_normalize", "domain_classify"} & names
    assert server.disabled_toolsets[Toolset.LLM] == "No language model is configured."


def test_llm_tools_and_status_report_when_health_check_fails():
    server = _server(False)
    names = set(server.list_tools())
    hidden = {
        "text_normalize", "text_disambiguate", "text_decompose",
        "text_mapping_cleanup", "domain_classify", "source_plan_assisted",
    }
    assert not hidden.intersection(names)
    assert server.list_prompts()
    llm = server.call("system_status")["components"]["llm"]
    assert llm["tools_available"] is False
    assert set(llm["hidden_tools"]) == hidden
    assert "offline" in llm["startup_check_detail"]


def test_llm_startup_timeout_hides_tools_and_reports_reason(monkeypatch):
    from groundworkers import server as server_module

    release = Event()

    class SlowLLM(FakeLLMAdapter):
        calls = 0

        def status(self):
            self.calls += 1
            if self.calls == 1:
                release.wait()
                return {"available": False, "detail": "offline"}
            return {"available": False, "detail": "offline"}

    monkeypatch.setattr(server_module, "LLM_STARTUP_CHECK_TIMEOUT_SECONDS", 0.02)
    stack = build_cdm_stack()
    add_chat_model(stack)
    config = build_app_config_from_stack(stack)
    app = build_application(config)
    app.adapters.llm = SlowLLM(False)  # type: ignore[assignment]
    try:
        server = create_server(config, app)
    finally:
        release.set()
    llm = server.call("system_status")["components"]["llm"]
    assert llm["tools_available"] is False
    assert "text_normalize" in llm["hidden_tools"]
    assert "timed out" in llm["startup_check_detail"]


def test_llm_startup_exception_hides_tools_and_reports_reason():
    class BrokenLLM(FakeLLMAdapter):
        def status(self):
            raise RuntimeError("provider failed")

        async def async_status(self):
            raise RuntimeError("provider failed")

    stack = build_cdm_stack()
    add_chat_model(stack)
    config = build_app_config_from_stack(stack)
    app = build_application(config)
    app.adapters.llm = BrokenLLM(False)  # type: ignore[assignment]
    server = create_server(config, app)
    llm = server.call("system_status")["components"]["llm"]
    assert llm["tools_available"] is False
    assert "text_normalize" in llm["hidden_tools"]
    assert "RuntimeError" in llm["startup_check_detail"]
