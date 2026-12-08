from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from tests.support import contract_probes as probes

BODY = {
    "total": 2,
    "paths": [
        {"steps": [{"target": {"id": 2}, "predicate": "Is a"}]},
        {"steps": [{"target": {"id": 3}, "predicate": "Maps to", "active": False}]},
    ],
}
IDS = "paths[].steps[].target.id"
ROW = {"path": "paths[].steps[]", "where": {"target.id": 3}}
RESPONSE = {
    "body": BODY,
    "text": "invalid argument 'limit'",
    "bytes": 64,
    "seconds": 2.0,
    "is_error": False,
}


@pytest.fixture
def oracle():
    oracle = Mock(spec=probes.Oracle)
    oracle.not_descendants.side_effect = lambda ids, ancestor: (
        sorted(ids - {2, 3}) if ancestor == 1 else sorted(ids)
    )
    return oracle


@pytest.mark.parametrize(
    ("name", "passing", "failing"),
    [
        ("max_bytes", 64, 63),
        ("max_seconds", 2.0, 1.99),
        ("rejected", False, True),
        ("equals", {"path": "total", "value": 2}, {"path": "total", "value": 3}),
        ("gte", {"path": "total", "value": 2}, {"path": "total", "value": 3}),
        ("ids_equal", {"path": IDS, "ids": [3, 2]}, {"path": IDS, "ids": [2]}),
        ("ids_include", {"path": IDS, "ids": [2]}, {"path": IDS, "ids": [4]}),
        ("ids_exclude", {"path": IDS, "ids": [4]}, {"path": IDS, "ids": [3]}),
        (
            "none_equal",
            {"path": "paths[].steps[].predicate", "values": ["Has Module"]},
            {"path": "paths[].steps[].predicate", "values": ["Maps to"]},
        ),
        (
            "all_descend_from",
            {"path": IDS, "ancestor": 1},
            {"path": IDS, "ancestor": 5},
        ),
        (
            "row",
            {**ROW, "any_of_fields": {"active": [False]}},
            {**ROW, "any_of_fields": {"active": [True]}},
        ),
    ],
)
def test_response_checks(name, passing, failing, oracle):
    assert probes.check_call({name: passing}, RESPONSE, oracle)[0] == probes.PASS
    assert probes.check_call({name: failing}, RESPONSE, oracle)[0] == probes.FAIL


def test_matches_database_passes_when_total_and_directions_match(oracle):
    body = {
        "total": 494,
        "direction_totals": {"outbound": 247, "inbound": 247},
    }
    response = {**RESPONSE, "body": body}
    oracle.relationship_total.return_value = {"outbound": 247, "inbound": 247}
    check = {
        "matches_database": {
            "count": "relationship_total",
            "concept_id": 1503297,
            "fields": {
                "total": "total",
                "outbound": "direction_totals.outbound",
                "inbound": "direction_totals.inbound",
            },
        }
    }

    status, message = probes.check_call(check, response, oracle)

    assert status == probes.PASS
    assert "total=494 (database total=494)" in message
    assert "direction_totals.outbound=247 (database outbound=247)" in message
    assert "direction_totals.inbound=247 (database inbound=247)" in message
    oracle.relationship_total.assert_called_once_with(1503297)


def test_matches_database_names_total_mismatch(oracle):
    body = {"total": 493, "direction_totals": {"outbound": 247, "inbound": 247}}
    response = {**RESPONSE, "body": body}
    oracle.relationship_total.return_value = {"outbound": 247, "inbound": 247}

    status, message = probes.check_call(
        {"matches_database": {"count": "relationship_total", "concept_id": 1503297}},
        response,
        oracle,
    )

    assert status == probes.FAIL
    assert "total=493 (database total=494)" in message


def test_matches_database_names_direction_mismatch(oracle):
    body = {"total": 494, "direction_totals": {"outbound": 246, "inbound": 248}}
    response = {**RESPONSE, "body": body}
    oracle.relationship_total.return_value = {"outbound": 247, "inbound": 247}

    status, message = probes.check_call(
        {"matches_database": {"count": "relationship_total", "concept_id": 1503297}},
        response,
        oracle,
    )

    assert status == probes.FAIL
    assert "direction_totals.outbound=246 (database outbound=247)" in message


@pytest.mark.parametrize("error_body", [False, True], ids=["mcp-error", "body-error"])
def test_rejection_and_error_message(error_body, oracle):
    response = {**RESPONSE, "is_error": not error_body, "body": {"error": error_body}}
    assert probes.check_call({"rejected": True}, response, oracle)[0] == probes.PASS
    assert (
        probes.check_call({"message_contains": "limit"}, response, oracle)[0]
        == probes.PASS
    )
    assert (
        probes.check_call({"message_contains": "offset"}, response, oracle)[0]
        == probes.FAIL
    )
    assert (
        probes.check_call({"message_contains": "limit"}, RESPONSE, oracle)[0]
        == probes.FAIL
    )
    assert (
        probes.check_call(
            {"equals": {"path": "error", "value": error_body}}, response, oracle
        )[0]
        == probes.FAIL
    )


def test_any_of_requires_every_check_in_one_branch(oracle):
    passes = {"equals": {"path": "total", "value": 2}}
    fails = {"rejected": True}
    check = {"any_of": [[fails], [passes, {"max_bytes": 64}]]}
    assert probes.check_call(check, RESPONSE, oracle)[0] == probes.PASS
    check = {"any_of": [[passes, fails], [fails, passes]]}
    assert probes.check_call(check, RESPONSE, oracle)[0] == probes.FAIL


def test_resolve_flattens_nested_lists_and_preserves_empty_results():
    assert probes.resolve(BODY, IDS) == [2, 3]
    assert probes.resolve(BODY, "total") == 2
    assert probes.resolve({"paths": []}, IDS) == []
    assert probes.resolve({"paths": [{"steps": []}]}, IDS) == []


@pytest.mark.parametrize("path", ["paths[].steps[].absent", "total[]", "paths.steps"])
def test_resolve_reports_missing_paths(path, oracle):
    with pytest.raises(probes.Missing, match=r"not found|not a list"):
        probes.resolve(BODY, path)
    assert (
        probes.check_call({"equals": {"path": path, "value": None}}, RESPONSE, oracle)[
            0
        ]
        == probes.FAIL
    )


@pytest.mark.parametrize(
    ("heavy", "fast", "expected"),
    [
        (6, 1, [probes.PASS, probes.PASS]),
        (6, 3, [probes.FAIL, probes.PASS]),
        (4, 1, [probes.PASS, probes.INCONCLUSIVE]),
    ],
)
def test_concurrent_timing_checks(monkeypatch, heavy, fast, expected):
    async def run():
        started = asyncio.Event()
        overlapped = asyncio.Event()

        async def call(tool, args):
            if tool == "heavy":
                started.set()
                await overlapped.wait()
                return {**RESPONSE, "seconds": heavy}
            assert started.is_set()
            overlapped.set()
            return {**RESPONSE, "seconds": fast}

        async def wait_for_heavy(_delay):
            await started.wait()

        monkeypatch.setattr(probes.asyncio, "sleep", wait_for_heavy)
        client = Mock(spec=probes.Client, call=call)
        probe = {
            "heavy": {"tool": "heavy", "args": {}},
            "fast": {"tool": "fast", "args": {}},
            "checks": [{"fast_max_seconds": 2}, {"min_heavy_seconds": 5}],
        }
        return await probes.run_concurrent(probe, client)

    assert [status for status, _ in asyncio.run(run())] == expected


@pytest.mark.parametrize(
    ("check", "pending", "expected"),
    [
        ({"max_bytes": 64}, None, (probes.PASS, 0)),
        ({"max_bytes": 63}, None, (probes.FAIL, 1)),
        ({"max_bytes": 63}, "tracking a fix", (probes.PENDING, 0)),
        ({"max_bytes": 64}, "tracking a fix", (probes.NOW_PASSING, 0)),
        ({"unknown_check": True}, "tracking a fix", (probes.ERROR, 1)),
    ],
)
def test_cli_exit_and_artifacts(
    tmp_path, monkeypatch, capsys, oracle, check, pending, expected
):
    status, exit_code = expected
    suite = tmp_path / "suites"
    suite.mkdir()
    probe = {
        "id": "selected",
        "description": "A selected contract.",
        "tool": "test",
        "checks": [check],
    }
    if pending:
        probe["pending"] = pending
    other = {**probe, "id": "other"}
    (suite / "fixture.yaml").write_text(
        json.dumps({"probes": [probe, other]}), encoding="utf-8"
    )
    monkeypatch.setattr(probes, "SUITE_DIR", suite)
    client = Mock(spec=probes.Client, call=AsyncMock(return_value=RESPONSE))

    async def run_all(selected, **_kwargs):
        return [await probes.run_probe(p, client, oracle) for p in selected]

    monkeypatch.setattr(probes, "run_all", run_all)
    output = tmp_path / "output"
    argv = ["--suite", "fixture", "--only", "selected", "--output-dir", str(output)]
    assert probes.main(argv) == exit_code
    client.call.assert_awaited_once_with("test", {})
    assert {p.name for p in output.iterdir()} == {"selected.json", "summary.md"}
    artifact = json.loads((output / "selected.json").read_text(encoding="utf-8"))
    assert artifact["status"] == status
    assert artifact.get("pending") == pending
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert f"| selected | {status} |" in summary
    assert summary in capsys.readouterr().out


def test_cli_fails_on_blocked_network_attempt_when_probes_pass(
    tmp_path, monkeypatch, capsys, oracle
):
    suite = tmp_path / "suites"
    suite.mkdir()
    probe = {
        "id": "selected",
        "description": "A selected contract.",
        "tool": "test",
        "checks": [{"max_bytes": 64}],
    }
    (suite / "fixture.yaml").write_text(
        json.dumps({"probes": [probe]}), encoding="utf-8"
    )
    monkeypatch.setattr(probes, "SUITE_DIR", suite)
    client = Mock(spec=probes.Client, call=AsyncMock(return_value=RESPONSE))
    attempt = {"api": "getaddrinfo", "host": "example.org", "port": 443, "stack": ["x.py:1 in f"]}

    async def run_all(selected, *, network_log, **_kwargs):
        network_log.write_text(json.dumps(attempt) + "\n", encoding="utf-8")
        return [await probes.run_probe(p, client, oracle) for p in selected]

    monkeypatch.setattr(probes, "run_all", run_all)
    output = tmp_path / "output"
    argv = ["--suite", "fixture", "--no-network", "--output-dir", str(output)]
    assert probes.main(argv) == 1
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "| selected | pass |" in summary
    assert "Blocked attempts: 1" in summary
    assert "`getaddrinfo` to `example.org:443`" in summary
    network = json.loads((output / "network.json").read_text(encoding="utf-8"))
    assert network["blocked"] == [attempt]
    capsys.readouterr()


def test_cli_reports_network_when_the_server_session_fails(tmp_path, monkeypatch, capsys):
    attempt = {"api": "socket.connect", "host": "203.0.113.8", "port": 443, "stack": []}

    async def run_all(selected, *, network_log, **_kwargs):
        network_log.write_text(json.dumps(attempt) + "\n", encoding="utf-8")
        raise ExceptionGroup("task group", [RuntimeError("server exited")])

    monkeypatch.setattr(probes, "run_all", run_all)
    output = tmp_path / "output"
    argv = ["--suite", "fixture", "--no-network", "--output-dir", str(output)]
    assert probes.main(argv) == 1
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "The server session failed: RuntimeError: server exited" in summary
    assert "Blocked attempts: 1" in summary
    network = json.loads((output / "network.json").read_text(encoding="utf-8"))
    assert network["blocked"] == [attempt]
    capsys.readouterr()


def test_cli_rejects_unknown_selection(monkeypatch, capsys):
    run_all = AsyncMock()
    monkeypatch.setattr(probes, "run_all", run_all)
    with pytest.raises(SystemExit) as exc:
        probes.main(["--suite", "fixture", "--only", "not-in-the-suite"])
    assert exc.value.code == 2
    assert "unknown probe IDs" in capsys.readouterr().err
    run_all.assert_not_called()


@pytest.mark.parametrize(
    ("actual", "expected", "status"),
    [
        (True, True, probes.PASS),
        ([True], [True], probes.PASS),
        ({"nested": [False]}, {"nested": [False]}, probes.PASS),
        (1, True, probes.FAIL),
        ([1], [True], probes.FAIL),
        ({"nested": [1]}, {"nested": [True]}, probes.FAIL),
    ],
)
def test_equals_distinguishes_boolean_and_numeric_types(
    actual, expected, status, oracle
):
    response = {**RESPONSE, "body": {"value": actual}}
    assert (
        probes.check_call(
            {"equals": {"path": "value", "value": expected}}, response, oracle
        )[0]
        == status
    )


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(0, False), ([1], [True]), ({"value": 0}, {"value": False})],
)
def test_row_matching_preserves_boolean_types(actual, expected, oracle):
    response = {**RESPONSE, "body": {"rows": [{"active": actual}]}}
    check = {
        "row": {
            "path": "rows",
            "where": {},
            "any_of_fields": {"active": [expected]},
        }
    }
    assert probes.check_call(check, response, oracle)[0] == probes.FAIL


@pytest.mark.parametrize("bad_id", [201826.9, "201826", True, None])
@pytest.mark.parametrize(
    "check_name", ["ids_equal", "ids_include", "ids_exclude", "all_descend_from"]
)
def test_id_checks_reject_non_integer_response_ids(bad_id, check_name, oracle):
    response = {**RESPONSE, "body": {"ids": [bad_id]}}
    check = (
        {"all_descend_from": {"path": "ids[]", "ancestor": 1}}
        if check_name == "all_descend_from"
        else {check_name: {"path": "ids[]", "ids": [201826]}}
    )
    with pytest.raises(ValueError, match="non-integer response IDs"):
        probes.check_call(check, response, oracle)
    oracle.not_descendants.assert_not_called()


def _run_guarded_socket(tmp_path, operation, *, allowlist="", before="pass"):
    log_path = tmp_path / "blocked.jsonl"
    environment = {
        **os.environ,
        "GROUNDWORKERS_NETWORK_LOG": str(log_path),
        "GROUNDWORKERS_NETWORK_ALLOW": allowlist,
    }
    source = (
        f"import socket; {before}; "
        "from tests.support.network_guard import install, _allowed; "
        f"install(); exec({operation!r})"
    )
    return subprocess.run(
        [sys.executable, "-c", source],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    ), log_path


@pytest.mark.parametrize(
    ("operation", "allowlist"),
    [
        (
            "server=socket.socket(); server.bind(('127.0.0.1', 0)); "
            "server.listen(); socket.create_connection(server.getsockname()[:2]).close()",
            "",
        ),
        (
            "server=socket.socket(socket.AF_INET6); server.bind(('::1', 0)); "
            "server.listen(); socket.create_connection(server.getsockname()[:2]).close()",
            "",
        ),
        (
            "import tempfile; path=tempfile.mktemp(); server=socket.socket(socket.AF_UNIX); "
            "server.bind(path); server.listen(); socket.socket(socket.AF_UNIX).connect(path)",
            "",
        ),
        (
            "assert _allowed('approved.internal', 5432, {'approved.internal:5432'})",
            "approved.internal:5432",
        ),
    ],
)
def test_network_guard_allows_local_and_explicit_destinations(
    tmp_path, operation, allowlist
):
    result, log_path = _run_guarded_socket(tmp_path, operation, allowlist=allowlist)
    assert result.returncode == 0
    assert not log_path.exists()


@pytest.mark.parametrize(
    ("allowlist", "port", "allowed"),
    [
        ("db.internal", 5432, True),
        ("db.internal:5432", 5432, True),
        ("db.internal:5432", 5433, False),
    ],
)
def test_network_guard_allows_addresses_resolved_from_allowed_names(
    tmp_path, allowlist, port, allowed
):
    # A fake resolver and a no-op connect keep this test off the network.
    before = (
        "socket.socket.connect = lambda self, address: None; "
        "socket.getaddrinfo = lambda host, port, *a, **k: "
        "[(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('192.0.2.10', port))]"
    )
    operation = (
        "socket.getaddrinfo('db.internal', 5432); "
        f"socket.socket().connect(('192.0.2.10', {port}))"
    )
    result, log_path = _run_guarded_socket(
        tmp_path, operation, allowlist=allowlist, before=before
    )
    assert (result.returncode == 0) is allowed, result.stderr
    assert log_path.exists() is not allowed


@pytest.mark.parametrize(
    ("operation", "api", "host", "port"),
    [
        ("socket.socket().connect(('203.0.113.8', 443))", "socket.connect", "203.0.113.8", 443),
        (
            "assert socket.socket().connect_ex(('203.0.113.8', 443)) != 0; raise SystemExit(3)",
            "socket.connect_ex",
            "203.0.113.8",
            443,
        ),
        ("socket.getaddrinfo('outside.example', 443)", "socket.getaddrinfo", "outside.example", 443),
        (
            "socket.create_connection(('outside.example', 443))",
            "socket.create_connection",
            "outside.example",
            443,
        ),
    ],
)
def test_network_guard_blocks_and_records_outside_destinations(
    tmp_path, operation, api, host, port
):
    result, log_path = _run_guarded_socket(tmp_path, operation)
    assert result.returncode != 0
    attempt = json.loads(log_path.read_text(encoding="utf-8"))
    assert (attempt["api"], attempt["host"], attempt["port"]) == (api, host, port)
    assert any("in <module>" in frame for frame in attempt["stack"])
