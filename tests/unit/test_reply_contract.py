from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Literal

from pydantic import Field

from groundworkers.base.errors import GroundworkersError
from groundworkers.base.replies import (
    ToolReply,
    clamp_limit,
    describe_truncation,
    response_size_truncation,
)
from groundworkers.base.results import trim_response_list
from groundworkers.base.server import GroundworkersMCPServer
from tests.support.agent_surface import collect_surface
from tests.support.mcp_test_utils import create_mcp_app as _mcp_app
from tests.support.mcp_test_utils import mcp_request as _call


class ProbeReply(ToolReply):
    item_fields = ("items",)

    value: str | None = None
    selected_parent: int | None = None
    answer: str | None = None
    total: int | None = None
    items: list[dict[str, Any]] | None = None
    other_items: list[dict[str, Any]] | None = None


def _probe_server() -> GroundworkersMCPServer:
    server = GroundworkersMCPServer("reply-probe")

    @server.tool("reply_probe", result_model=ProbeReply)
    def reply_probe(
        case: Literal[
            "ok",
            "no_match",
            "partial",
            "partial_invalid",
            "missing_status",
            "invalid_status",
            "warning",
            "reduced",
        ],
        query: str = "default query",
        limit: int = 10,
        domain: str | None = None,
        active_only: bool = True,
        per_channel_limit: int = 900,
    ) -> dict[str, Any]:
        if case == "no_match":
            return {
                "status": "no_match",
                "warnings": [],
                "truncation": {},
                "effective_params": {},
                "selected_parent": None,
            }
        if case == "partial":
            return {
                "status": "partial",
                "items": [{"status": "ok"}, {"status": "no_match"}],
                "other_items": [{"id": 1}],
                "untyped_rows": [{"id": 1}],
            }
        if case == "partial_invalid":
            return {"status": "partial", "items": [{"id": 1}]}
        if case == "missing_status":
            return {"value": "missing"}
        if case == "invalid_status":
            return {"status": "complete", "value": "invalid"}
        if case == "warning":
            return {"status": "ok", "value": "warn", "warnings": ["Skipped one."]}
        if case == "reduced":
            clamp = clamp_limit("per_channel_limit", per_channel_limit, 3)
            return {
                "status": "ok",
                "value": query,
                "effective_params": clamp.effective_params,
            }
        return {"status": "ok", "value": "ok", "selected_parent": None, "answer": None}

    @server.tool("legacy_probe")
    def legacy_probe(limit: int = 5, domain: str | None = None) -> dict[str, Any]:
        return {
            "query": "x",
            "status": "no_match",
            "warnings": [],
            "selected_parent": None,
        }

    @server.tool("limit_probe", result_model=ProbeReply)
    def limit_probe(limit: Annotated[int, Field(ge=1, le=1000)] = 900):
        clamp = clamp_limit("limit", limit, 500)
        all_items = [{"id": item} for item in range(2000)]
        items = all_items[: clamp.value]
        truncation = describe_truncation(
            "limit",
            returned=len(items),
            total=len(all_items),
            next_offset=len(items),
        )
        return {
            "status": "ok",
            "items": items,
            "total": len(all_items),
            "effective_params": clamp.effective_params,
            "truncation": truncation,
        }

    @server.tool("size_probe", result_model=ProbeReply)
    def size_probe(with_page_metadata: bool = True):
        total = 200
        response: dict[str, Any] = {
            "items": [{"value": "x" * 1200} for _ in range(total)]
        }
        if with_page_metadata:
            response.update(returned=total, total=total, next_offset=None)

        def update_trimmed(candidate: dict[str, Any]) -> None:
            candidate["returned"] = len(candidate["items"])
            candidate["next_offset"] = candidate["returned"]

        trimmed = trim_response_list(
            response,
            "items",
            update_trimmed=update_trimmed if with_page_metadata else None,
        )
        return {
            "status": "ok",
            "items": trimmed[0]["items"],
            "total": total,
            "truncation": response_size_truncation(trimmed, list_key="items"),
        }

    @server.tool("validation_probe")
    def validation_probe(
        required_name: str,
        limit: Annotated[int, Field(ge=1, le=5)] = 5,
        state: Literal["ready", "done"] = "ready",
        states: list[Literal["ready", "done"]] | None = None,
        ids: Annotated[list[int], Field(min_length=2)] = [1, 2],
    ) -> dict[str, Any]:
        return {"required_name": required_name, "limit": limit, "state": state}

    @server.tool("failure_probe")
    def failure_probe(return_dict: bool = False) -> dict[str, Any]:
        if return_dict:
            return {
                "error": True,
                "code": "QUERY_TIMEOUT",
                "message": "The database query timed out.",
                "hint": "Check postgresql://user:hint-password@db/omop",
            }
        raise GroundworkersError(
            "QUERY_TIMEOUT",
            "The database query timed out. Narrow the request and try again.",
            target="limit",
            hint="Pass a smaller limit.",
        )

    return server


def _call_json(app: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = asyncio.run(_call(app, name, arguments))
    assert result.isError is False
    return json.loads(result.content[0].text)


def _body(result: Any) -> dict[str, Any]:
    assert result.isError is True
    assert result.structuredContent is None
    return json.loads(result.content[0].text)


def test_non_opted_in_tool_is_byte_for_byte_unchanged():
    expected = {
        "query": "x",
        "status": "no_match",
        "warnings": [],
        "selected_parent": None,
    }
    result = asyncio.run(_call(_mcp_app(_probe_server()), "legacy_probe", {}))
    assert result.isError is False
    assert result.structuredContent == expected
    assert result.content[0].text == json.dumps(expected, indent=2)


def test_opted_in_reply_keeps_payload_nulls_and_drops_only_empty_reply_fields():
    result = asyncio.run(
        _call(_mcp_app(_probe_server()), "reply_probe", {"case": "ok"})
    )
    payload = json.loads(result.content[0].text)
    assert payload["selected_parent"] is None
    assert payload["answer"] is None
    assert payload["status"] == "ok"
    assert "warnings" not in payload
    assert "truncation" not in payload
    assert "effective_params" in payload
    assert payload["effective_params"] == {
        "query": "default query",
        "limit": 10,
        "active_only": True,
        "per_channel_limit": 900,
    }
    assert "domain" not in payload


def test_reply_fields_and_result_schema_over_real_mcp_session():
    server = _probe_server()
    schema = next(
        tool
        for tool in collect_surface(server)["tools"]
        if tool["name"] == "reply_probe"
    )["outputSchema"]
    assert {"status", "warnings", "truncation", "effective_params"} <= set(
        schema["properties"]
    )
    assert "status" in schema.get("required", [])
    assert not {"warnings", "truncation", "effective_params"} & set(
        schema.get("required", [])
    )
    app = _mcp_app(server)

    no_match = json.loads(
        asyncio.run(_call(app, "reply_probe", {"case": "no_match"})).content[0].text
    )
    assert no_match["status"] == "no_match"
    assert no_match["selected_parent"] is None
    assert "warnings" not in no_match

    partial = json.loads(
        asyncio.run(_call(app, "reply_probe", {"case": "partial"})).content[0].text
    )
    assert partial["status"] == "partial"
    assert [item["status"] for item in partial["items"]] == ["ok", "no_match"]
    assert partial["other_items"] == [{"id": 1}]

    warning = json.loads(
        asyncio.run(_call(app, "reply_probe", {"case": "warning"})).content[0].text
    )
    assert warning["warnings"] == ["Skipped one."]


def test_missing_or_invalid_status_and_partial_items_are_output_errors():
    app = _mcp_app(_probe_server())
    for case in ("missing_status", "invalid_status", "partial_invalid"):
        body = _body(asyncio.run(_call(app, "reply_probe", {"case": case})))
        assert body["code"] == "INTERNAL_ERROR"


def test_partial_reply_requires_an_explicit_item_field():
    class UndeclaredReply(ToolReply):
        items: list[dict[str, str]]

    server = GroundworkersMCPServer("reply-test")

    @server.tool("batch", result_model=UndeclaredReply)
    def batch() -> dict[str, Any]:
        return {"status": "partial", "items": [{"status": "ok"}]}

    result = asyncio.run(_call(_mcp_app(server), "batch", {}))
    assert _body(result)["code"] == "INTERNAL_ERROR"


def test_limit_helpers_clamp_before_query_and_describe_the_cut():
    payload = _call_json(_mcp_app(_probe_server()), "limit_probe", {"limit": 900})
    assert len(payload["items"]) == 500
    assert payload["effective_params"] == {"limit": 500}
    assert payload["truncation"] == {
        "truncated": True,
        "reason": "limit",
        "returned": 500,
        "total": 2000,
        "next_offset": 500,
    }


def test_unknown_total_without_next_offset_does_not_report_a_cut():
    assert describe_truncation("limit", returned=3) is None
    truncation = describe_truncation("limit", returned=3, next_offset=3)
    assert truncation is not None
    assert truncation.model_dump() == {
        "truncated": True,
        "reason": "limit",
        "returned": 3,
        "total": None,
        "next_offset": 3,
    }


def test_response_size_converter_uses_real_trimmed_payload():
    payload = _call_json(_mcp_app(_probe_server()), "size_probe", {})
    assert 0 < len(payload["items"]) < 200
    assert payload["truncation"] == {
        "truncated": True,
        "reason": "response_size",
        "returned": len(payload["items"]),
        "total": 200,
        "next_offset": len(payload["items"]),
    }

    payload = _call_json(
        _mcp_app(_probe_server()), "size_probe", {"with_page_metadata": False}
    )
    assert 0 < len(payload["items"]) < 200
    assert payload["truncation"] == {
        "truncated": True,
        "reason": "response_size",
        "returned": len(payload["items"]),
        "total": None,
        "next_offset": None,
    }


def test_effective_params_excludes_none_and_caller_supplied_values():
    result = asyncio.run(
        _call(
            _mcp_app(_probe_server()),
            "reply_probe",
            {"case": "reduced", "query": "supplied", "active_only": False},
        )
    )
    payload = json.loads(result.content[0].text)
    assert payload["effective_params"] == {
        "per_channel_limit": 3,
        "limit": 10,
    }
    in_process = _probe_server().call("reply_probe", case="ok")
    assert "effective_params" not in in_process


def test_argument_validation_messages_use_pydantic_text_and_json_bodies():
    app = _mcp_app(_probe_server())
    cases = [
        ({"limit": 9, "required_name": "x"}, "limit", "less than or equal to 5"),
        ({"limit": 1}, "required_name", "Field required"),
        ({"limit": "bad", "required_name": "x"}, "limit", "valid integer"),
        ({"required_name": "x", "state": "unknown"}, "state", "'ready' or 'done'"),
        (
            {"required_name": "x", "states": ["unknown"]},
            "states.0",
            "'ready' or 'done'",
        ),
        ({"required_name": "x", "ids": []}, "ids", "at least 2 items"),
    ]
    for arguments, target, expected_text in cases:
        body = _body(asyncio.run(_call(app, "validation_probe", arguments)))
        assert body["code"] == "INVALID_INPUT"
        assert body["target"] == target
        assert target in body["message"]
        assert expected_text in body["message"]
        assert "hint" not in body
        assert "characters" not in body["message"]
        assert "type=" not in body["message"]
        assert "errors.pydantic.dev" not in body["message"]

    both = _body(
        asyncio.run(
            _call(
                app,
                "validation_probe",
                {"required_name": "x", "limit": 0, "state": "unknown"},
            )
        )
    )
    assert both["target"] == "limit"
    assert "limit: Input should be greater than or equal to 1" in both["message"]
    assert "state: Input should be 'ready' or 'done'" in both["message"]


def test_tool_failures_and_undeclared_arguments_use_mcp_error_channel():
    server = _probe_server()
    app = _mcp_app(server)
    failure = _body(asyncio.run(_call(app, "failure_probe", {})))
    assert failure["code"] == "QUERY_TIMEOUT"
    assert failure["retryable"] is True
    assert failure["target"] == "limit"
    assert failure["hint"] == "Pass a smaller limit."

    raw_failure = _body(asyncio.run(_call(app, "failure_probe", {"return_dict": True})))
    assert raw_failure["hint"] == "Check postgresql://user:***@db/omop"

    undeclared = _body(
        asyncio.run(_call(app, "reply_probe", {"case": "ok", "unlisted": "value"}))
    )
    assert undeclared["code"] == "INVALID_INPUT"
    assert undeclared["target"] == "unlisted"
    assert undeclared["hint"] == "Check the tool's argument names and bounds."
    assert "unlisted" in undeclared["message"]
    assert server.call("failure_probe")["retryable"] is True


def test_batch_status_follows_the_items_left_after_trimming():
    from groundworkers.base.replies import fit_batch_reply

    ok_items = [{"status": "ok", "payload": "x" * 2000} for _ in range(60)]
    failed = {"status": "error", "error": {"code": "NOT_FOUND", "message": "missing"}}
    reply = fit_batch_reply({"status": "ok", "results": [*ok_items, failed]}, "results")

    assert reply["truncation"]["total"] == 61
    assert reply["truncation"]["returned"] < 61
    assert reply["status"] == "ok"

    small = fit_batch_reply({"status": "ok", "results": [ok_items[0], failed]}, "results")
    assert small["status"] == "partial"
    assert "truncation" not in small
