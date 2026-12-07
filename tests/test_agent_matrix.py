from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.agent_matrix import runner
from tests.support.agent_matrix.common import read_json, write_json
from tests.support.agent_matrix.score import (
    compare_sets,
    ensure_release,
    extract_answer,
    grade_answer,
    increase_over_ten_percent,
    recovered,
    score_run,
    score_set,
    tool_selection,
)

FIXTURES = Path(__file__).parent / "support" / "agent_matrix" / "fixtures"
CASE = {"id": "sample", "held_out": False, "answer": "concept",
        "expected_tools": ["lookup"], "distractor_tools": ["distractor"]}


def answer(ids=(), value=None, status="ok"):
    return {"status": status, "concept_ids": list(ids), "answer": value}


@pytest.fixture
def transcripts():
    return read_json(FIXTURES / "transcripts.json")


@pytest.mark.parametrize(("text", "expected", "error"), [
    ("Result: ```json\n" + json.dumps(answer([42])) + "\n```", answer([42]), None),
    ("nothing structured", None, "missing JSON answer"),
    (None, None, "missing JSON answer"),
    ('Result {"status": "ok",', None, "malformed JSON answer"),
    ('Result {"status": "ok", "answer": null}', None, "invalid JSON answer contract"),
    (json.dumps(answer([True])), None, "invalid JSON answer contract"),
    ('An unrelated {"metadata": 1}. ' + json.dumps(answer(value=False)), answer(value=False), None),
])
def test_extract_answer(text, expected, error):
    assert extract_answer(text) == (expected, error)


@pytest.mark.parametrize(("kind", "candidate", "gold", "grade"), [
    ("concept", answer([42]), answer([42]), (True, None, None)),
    ("concept", answer([42, 43]), answer([42]), (False, None, None)),
    ("concept", answer([42, 42]), answer([42]), (False, None, None)),
    ("boolean", answer(value=False), answer(value=False), (True, None, None)),
    ("boolean", answer(value=0), answer(value=False), (False, None, None)),
    ("count", answer(value=1), answer(value=1), (True, None, None)),
    ("count", answer(value=True), answer(value=1), (False, None, None)),
    ("count", answer(value=2), answer(value=1), (False, None, None)),
    ("set", answer([44, 42, 42], value=2), answer([42, 44]), (True, 1.0, 1.0)),
    ("set", answer([42, 43]), answer([42, 44, 45]), (False, 0.5, 1 / 3)),
    ("set", answer(), answer(), (True, 1.0, 1.0)),
    ("set", answer(status="no_match"), answer([42]), (False, 0.0, 0.0)),
    ("status", answer(status="no_match"), answer(status="no_match"), (True, None, None)),
    ("status", answer(value=False, status="ambiguous"), answer([42, 44], status="ambiguous"), (True, None, None)),
    ("status", answer(status="no_match"), answer([42, 44], status="ambiguous"), (False, None, None)),
])
def test_grade_answer(kind, candidate, gold, grade):
    assert grade_answer(candidate, gold, kind) == grade


def test_score_transcripts(transcripts):
    row = score_run(CASE, answer([42]), transcripts["recovered"])
    assert row["success"] and row["tool_selection"] and row["recovered"]
    assert row["schema_rejections"] == row["application_errors"] == 1
    assert (row["calls"], row["input_tokens"], row["output_tokens"], row["total_tokens"]) == (
        3, 150, 30, 180
    )
    assert row["wall_seconds"] == 12.5
    wrong_tool = score_run(CASE, answer([42]), transcripts["wrong_first_tool"])
    assert wrong_tool["success"] and not wrong_tool["tool_selection"]
    timeout = score_run(CASE, answer([42]), transcripts["timeout"])
    assert not timeout["success"]
    assert timeout["failure"] == "run wall-time limit reached"
    assert timeout["calls"] == 1
    assert timeout["total_tokens"] is None
    assert not timeout["recovered"]


def test_tool_choice_without_annotation_or_expected_call():
    assert tool_selection({}, [{"tool": "lookup"}]) is None
    assert tool_selection(CASE, [{"tool": "alternative"}]) is False
    assert tool_selection(CASE, [{"tool": "lookup"}, {"tool": "distractor"}]) is True


def test_recovery_requires_followup_after_error(transcripts):
    calls = deepcopy(transcripts["recovered"]["calls"])
    calls[-1]["started"] = 0.9
    assert not recovered(calls)


def test_error_classification(transcripts):
    for call in transcripts["recovered"]["calls"]:
        assert runner.tool_outcome(call["result"]) == call["outcome"]


@pytest.fixture
def scored_sets(tmp_path, transcripts):
    client = {"runner": "claude", "model": "test-model", "effort": "medium",
              "vocabulary_release": "test release", "reps": 3,
              "server_config": {"groundworkers": {}}}
    oracle = {"vocabulary_release": "test release", "answers": {"sample": answer([42])}}
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    oracle_path = tmp_path / "oracle.json"
    write_json(oracle_path, oracle)
    for directory in (baseline, candidate):
        directory.mkdir()
        write_json(directory / "client.json", client)
        write_json(directory / "server.json", {"tools": ["concept_get", "concept_ground"]})
        write_json(directory / "scenarios.json", [CASE])
        for rep, run in enumerate(transcripts.values(), 1):
            path = directory / "sample" / f"rep-{rep}" / "run.json"
            path.parent.mkdir(parents=True)
            write_json(path, run)
        score_set(directory, oracle_path)
    return baseline, candidate


def test_score_summary_and_compare(scored_sets):
    baseline, candidate = scored_sets
    report, regression = compare_sets(baseline, candidate)
    assert not regression
    assert "No regression detected." in report and "noise" in report
    summary = (baseline / "summary.md").read_text()
    assert "| Tuning | 3/3 | 2 | 1/1 |" in summary
    assert "| sample | 2/3 | 2/3 | 2/3 |" in summary
    broken = candidate / "sample" / "rep-1" / "run.json"
    run = read_json(broken)
    run["final_answer"] = json.dumps(answer([43]))
    write_json(broken, run)
    score_set(candidate)
    report, regression = compare_sets(baseline, candidate)
    assert regression
    assert "| Scenarios passing a majority of repetitions | 1 | 0 | yes |" in report
    assert "No longer passing: sample." in report


@pytest.mark.parametrize("key", [
    "runner", "model", "effort", "vocabulary_release", "sampling", "api", "provider",
    "turn_cap", "request_timeout_seconds", "wall_timeout_seconds", "flags",
])
def test_compare_refuses_incompatible_clients(scored_sets, key):
    baseline, candidate = scored_sets
    record = candidate / "client.json"
    client = read_json(record)
    client[key] = "different"
    write_json(record, client)
    with pytest.raises(ValueError, match=f"incompatible {key}"):
        compare_sets(baseline, candidate)


def test_compare_flags_cost_regressions(scored_sets):
    baseline, candidate = scored_sets
    for path in candidate.glob("sample/*/run.json"):
        record = read_json(path)
        record["calls"] *= 2
        if record["usage"]:
            record["usage"]["prompt_tokens"] *= 2
        write_json(path, record)
    score_set(candidate)
    report, regression = compare_sets(baseline, candidate)
    assert regression
    assert "| Median calls per run | 2 | 4 | yes |" in report
    assert "| Median tokens per run | 160.0 | 295.0 | yes |" in report


@pytest.mark.parametrize(("before", "after", "regression"), [
    (10, 11, False), (10, 12, True), (10, 9, False), (0, 1, True), (None, 12, False),
])
def test_cost_threshold(before, after, regression):
    assert increase_over_ten_percent(before, after) is regression


def test_comparison_refuses_partial_run(scored_sets):
    baseline, candidate = scored_sets
    (candidate / "sample" / "rep-3" / "run.json").rename(candidate / "incomplete.json")
    assert "unattempted or incomplete (1)" in score_set(candidate)
    with pytest.raises(ValueError, match="every planned repetition"):
        compare_sets(baseline, candidate)


def test_vocabulary_release_guard(scored_sets, tmp_path):
    baseline, _ = scored_sets
    oracle = tmp_path / "mismatched-oracle.json"
    write_json(oracle, {"vocabulary_release": "other release"})
    with pytest.raises(ValueError, match="vocabulary release mismatch"):
        score_set(baseline, oracle)
    with pytest.raises(ValueError, match="vocabulary release mismatch"):
        ensure_release({}, {})


@pytest.mark.parametrize("arm", ["local", "openrouter"])
def test_chat_loop_preserves_instructions_schema_and_tool_result(tmp_path, monkeypatch, arm):
    schema = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    full_text = "é" * 32768
    routing = {"only": ["provider/fp8"], "allow_fallbacks": False}
    reasoning = [{"type": "reasoning.encrypted", "data": "opaque"}]
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")

    class Session:
        async def initialize(self):
            return SimpleNamespace(instructions="Original server instructions.")

        async def list_tools(self):
            return SimpleNamespace(tools=[
                SimpleNamespace(name="lookup", description="Lookup.", inputSchema=schema)
            ])

        async def call_tool(self, name, arguments):
            assert (name, arguments) == ("lookup", {"id": 42})
            return SimpleNamespace(model_dump=lambda **_: {
                "content": [{"type": "text", "text": full_text}],
            })

    async def completion(http, api, body, log):
        assert body["messages"][0]["content"].endswith("Original server instructions.")
        assert body["tools"][0]["function"]["parameters"] == schema
        if arm == "openrouter":
            assert http.headers["Authorization"] == "Bearer fake-key"
            assert body["provider"] == routing
        else:
            assert "Authorization" not in http.headers
            assert "provider" not in body
        if body["messages"][-1]["role"] == "user":
            message = {"content": "I will look up the concept.", "tool_calls": [
                {"id": "one", "type": "function", "function": {
                    "name": "lookup", "arguments": '{"id": 42}',
                }},
            ], "reasoning_details": reasoning}
        else:
            assistant = body["messages"][-2]
            assert assistant["content"] == "I will look up the concept."
            expected_reasoning = reasoning if arm == "openrouter" else None
            assert assistant.get("reasoning_details") == expected_reasoning
            assert body["messages"][-1]["content"] == full_text
            message = {"content": json.dumps(answer([42]))}
        return {"choices": [{"message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    monkeypatch.setattr(runner, "ask_model", completion)
    record = {"task": "Find the concept.", "calls": [], "usage": {}, "missing_usage": set()}
    client = {"runner": arm, "model": "fake", "api": "fake",
              "request_timeout_seconds": 600, "provider": routing}
    with (tmp_path / "transcript.jsonl").open("w", encoding="utf-8") as log:
        asyncio.run(runner.local_loop(Session(), log, record, client))
    assert "fake-key" not in (tmp_path / "transcript.jsonl").read_text()
    assert record["calls"][0]["bytes"] == 65536
    assert record["usage"] == {"prompt_tokens": 20, "completion_tokens": 10}
    assert extract_answer(record["final_answer"])[0] == answer([42])


def test_cancellation_records_started_run(tmp_path, monkeypatch):
    async def cancel_run(*_):
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "run_local", cancel_run)
    client = {"runner": "local", "wall_timeout_seconds": 240}
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner.run_one(tmp_path, Path("scratch.toml"), client, {
            **CASE, "task": "Find the concept.",
        }, 1))
    assert read_json(tmp_path / "sample" / "rep-1" / "run.json")["failure"] == "run interrupted"


def test_repeated_transport_errors_stop_scheduling(tmp_path, monkeypatch):
    attempts = []

    async def failed_run(output, config, client, case, rep):
        attempts.append((case["id"], rep))
        return False, True

    monkeypatch.setattr(runner, "run_one", failed_run)
    asyncio.run(runner.run_repetitions(
        tmp_path, Path("scratch.toml"), [CASE], {"jobs": 2, "reps": 4}
    ))
    assert attempts == [("sample", 1), ("sample", 2), ("sample", 3)]
    assert (tmp_path / "stopped.txt").exists()


def test_scoring_requires_the_run_sets_own_oracle(scored_sets):
    baseline, _ = scored_sets
    (baseline / "oracle.json").unlink()
    with pytest.raises(ValueError, match=r"has no oracle\.json"):
        score_set(baseline)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"arm": "local", "api": None, "model": None}, "needs --api and --model"),
        ({"arm": "local", "api": "http://127.0.0.1:9/v1", "model": None}, "needs --api and --model"),
        ({"arm": "claude", "api": "http://127.0.0.1:9/v1", "model": None}, "only available for the local arm"),
    ],
)
def test_run_options_name_the_local_model(options, message):
    from tests.support.agent_matrix.__main__ import validate_run_options

    args = SimpleNamespace(provider=None, **options)
    with pytest.raises(ValueError, match=message):
        validate_run_options(args)


@pytest.mark.parametrize(
    ("query", "extra", "expected"),
    [
        ({"op": "mapping", "vocabulary": "OPCS4", "code": "H01.9"}, [], {"OPCS4"}),
        (
            {"op": "ancestry", "target": {"name": "a", "vocabulary": "LOINC"},
             "parent": {"name": "b", "vocabulary": "SNOMED"}},
            [], {"LOINC", "SNOMED"},
        ),
        (
            {"op": "named_set", "targets": [{"name": "a", "vocabulary": "RxNorm"}]},
            ["ATC"], {"RxNorm", "ATC"},
        ),
    ],
)
def test_required_vocabularies(query, extra, expected):
    from tests.support.agent_matrix.oracle import required_vocabularies

    case = {"id": "x", "oracle": query, "requires_vocabularies": extra}
    assert required_vocabularies(case) == expected


def test_scenarios_needing_missing_vocabularies_are_skipped():
    from tests.support.agent_matrix.oracle import partition_by_vocabulary

    cases = [
        {"id": "snomed-only", "oracle": {"op": "exact", "target": {"name": "a", "vocabulary": "SNOMED"}}},
        {"id": "needs-opcs", "oracle": {"op": "mapping", "vocabulary": "OPCS4", "code": "H01.9"}},
    ]
    runnable, skipped = partition_by_vocabulary(cases, {"SNOMED"})
    assert [case["id"] for case in runnable] == ["snomed-only"]
    assert skipped == {"needs-opcs": ["OPCS4"]}


def test_summary_lists_skipped_scenarios(scored_sets):
    baseline, _ = scored_sets
    oracle = read_json(baseline / "oracle.json")
    write_json(baseline / "oracle.json", {**oracle, "skipped": {"needs-opcs": ["OPCS4"]}})
    report = score_set(baseline)
    assert "## Skipped" in report
    assert "- needs-opcs: OPCS4" in report


def test_compare_refuses_different_tool_surfaces(scored_sets):
    baseline, candidate = scored_sets
    write_json(candidate / "server.json", {"tools": ["concept_get", "concept_ground", "text_normalize"]})
    with pytest.raises(ValueError, match="advertised tools differ: text_normalize"):
        compare_sets(baseline, candidate)


def test_compare_refuses_different_server_configuration(scored_sets):
    baseline, candidate = scored_sets
    client = read_json(candidate / "client.json")
    client["server_config"] = {"groundworkers": {"llm_model_name": "chat_model"}}
    write_json(candidate / "client.json", client)
    with pytest.raises(ValueError, match=r"incompatible server_config$"):
        compare_sets(baseline, candidate)


def test_compare_warns_on_claude_code_version(scored_sets):
    baseline, candidate = scored_sets
    for path, version in ((baseline, "2.1.0"), (candidate, "2.2.0")):
        client = read_json(path / "client.json")
        client["claude_version"] = version
        write_json(path / "client.json", client)
    report, regression = compare_sets(baseline, candidate)
    assert not regression
    assert "Claude Code versions differ: 2.1.0 and 2.2.0." in report


def test_passing_scenarios_catch_a_swap():
    from tests.support.agent_matrix.score import passing_scenarios

    def rows(passing, failing):
        return [{"scenario": s, "success": True} for s in passing for _ in range(3)] + [
            {"scenario": s, "success": False} for s in failing for _ in range(3)
        ]

    before = passing_scenarios(rows(["a"], ["b"]))
    after = passing_scenarios(rows(["b"], ["a"]))
    assert len(before) == len(after)
    assert before - after == {"a"}
