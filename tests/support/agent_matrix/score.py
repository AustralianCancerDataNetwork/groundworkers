from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from .common import read_json, write_json

ANSWER_KEYS = {"status", "concept_ids", "answer"}
ERRORS = {"schema_rejection", "application_error"}
SCORE_COLUMNS = (
    "scenario", "held_out", "repetition", "success", "failure", "set_precision", "set_recall",
    "tool_selection", "schema_rejections", "application_errors", "calls", "input_tokens",
    "output_tokens", "total_tokens", "wall_seconds", "recovered", "answer_signature",
)


def valid_answer(value: dict[str, Any]) -> bool:
    return (
        set(value) == ANSWER_KEYS
        and value["status"] in ("ok", "ambiguous", "no_match")
        and isinstance(value["concept_ids"], list)
        and all(type(item) is int and item > 0 for item in value["concept_ids"])
        and (value["answer"] is None or type(value["answer"]) in (bool, int))
    )


def extract_answer(text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(text, str) or "{" not in text:
        return None, "missing JSON answer"
    decoder = json.JSONDecoder()
    answer = None
    reason = "missing JSON answer"
    cursor = text.find("{")
    while cursor >= 0:
        try:
            value, end = decoder.raw_decode(text, cursor)
        except ValueError:
            reason = "malformed JSON answer"
            end = cursor + 1
        else:
            if valid_answer(value):
                answer = value
            elif ANSWER_KEYS.intersection(value):
                reason = "invalid JSON answer contract"
        cursor = text.find("{", end)
    return (answer, None) if answer is not None else (None, reason)


def grade_answer(
    answer: dict[str, Any], gold: dict[str, Any], kind: str
) -> tuple[bool, float | None, float | None]:
    if answer["status"] != gold["status"]:
        return (False, 0.0, 0.0) if kind == "set" else (False, None, None)
    if kind == "status":
        return True, None, None
    if kind == "set":
        actual, expected = set(answer["concept_ids"]), set(gold["concept_ids"])
        hits = len(actual & expected)
        precision = hits / len(actual) if actual else float(not expected)
        recall = hits / len(expected) if expected else float(not actual)
        return actual == expected, precision, recall
    if kind == "concept":
        return answer["concept_ids"] == gold["concept_ids"], None, None
    actual, expected = answer["answer"], gold["answer"]
    return type(actual) is type(expected) and actual == expected, None, None


def tool_selection(case: dict[str, Any], calls: list[dict[str, Any]]) -> bool | None:
    expected = set(case.get("expected_tools", []))
    if not expected:
        return None
    distractors = set(case.get("distractor_tools", []))
    for call in calls:
        if call["tool"] in expected:
            return True
        if call["tool"] in distractors:
            break
    return False


def recovered(calls: list[dict[str, Any]]) -> bool:
    error_times = [call["ended"] for call in calls if call.get("outcome") in ERRORS]
    if not error_times:
        return False
    first_error = min(error_times)
    return any(call.get("outcome") == "ok" and call["started"] >= first_error for call in calls)


def answer_signature(answer: dict[str, Any], kind: str) -> str:
    ids = sorted(set(answer["concept_ids"])) if kind in {"concept", "set"} else []
    value = answer["answer"] if kind in {"boolean", "count"} else None
    return json.dumps([answer["status"], ids, value])


def score_run(
    case: dict[str, Any], gold: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    answer, extraction_failure = extract_answer(run.get("final_answer"))
    reason = run.get("failure") or extraction_failure
    precision = recall = signature = None
    success = False
    if reason is None and answer is not None:
        success, precision, recall = grade_answer(answer, gold, case["answer"])
        reason = None if success else "oracle mismatch"
        signature = answer_signature(answer, case["answer"])
    calls = run["calls"]
    invalid = Counter(call.get("outcome") for call in calls)
    usage = run["usage"]
    input_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    return {
        "scenario": case["id"], "held_out": case["held_out"], "repetition": run["repetition"],
        "success": success, "failure": reason, "set_precision": precision, "set_recall": recall,
        "tool_selection": tool_selection(case, calls),
        "schema_rejections": invalid["schema_rejection"], "application_errors": invalid["application_error"],
        "calls": len(calls), "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens if None not in (input_tokens, output_tokens) else None,
        "wall_seconds": run["wall_seconds"], "recovered": recovered(calls), "answer_signature": signature,
    }


def ensure_release(client: dict[str, Any], oracle: dict[str, Any]) -> None:
    actual, expected = client.get("vocabulary_release"), oracle.get("vocabulary_release")
    if not actual or actual != expected:
        raise ValueError(f"vocabulary release mismatch: run set {actual!r}, oracle {expected!r}")


def attempts_by_scenario(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"]].append(row)
    return grouped


def summarize_metric(rows: list[dict[str, Any]], key: str) -> float | int | None:
    values = [row[key] for row in rows if row[key] is not None]
    return median(values) if values else None


def cells(rows: list[dict[str, Any]], keys: list[str]) -> str:
    values = [summarize_metric(rows, key) for key in keys]
    return " | ".join("—" if value is None else f"{value:g}" for value in values)


def passing_scenarios(rows: list[dict[str, Any]]) -> set[str]:
    return {
        scenario for scenario, group in attempts_by_scenario(rows).items()
        if sum(row["success"] for row in group) > len(group) / 2
    }


# Settings that must match for two run sets to be comparable. Version, commit, date and
# concurrency are expected to differ and do not affect scores.
COMPARED_SETTINGS = (
    "runner", "model", "effort", "vocabulary_release", "sampling", "reps", "system_prompt",
    "provider", "api", "turn_cap", "request_timeout_seconds", "wall_timeout_seconds",
    "flags", "server_config",
)


def check_comparable_settings(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Raise on settings that make run sets incomparable; return warnings for the rest."""
    for key in COMPARED_SETTINGS:
        old, new = before.get(key), after.get(key)
        if old != new:
            detail = "" if isinstance(old, dict) or isinstance(new, dict) else f": {old!r} vs {new!r}"
            raise ValueError(f"incompatible {key}{detail}")
    warnings = []
    if before.get("claude_version") != after.get("claude_version"):
        warnings.append(
            f"Claude Code versions differ: {before.get('claude_version')} and "
            f"{after.get('claude_version')}."
        )
    return warnings


def summary(
    client: dict[str, Any],
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    skipped: dict[str, list[str]] | None = None,
) -> str:
    reps = client["reps"]
    grouped = attempts_by_scenario(rows)
    tools = client["server_config"]["groundworkers"]
    chat = "configured" if tools.get("llm_model_name") else "disabled"
    report = [
        "# Agent matrix", "",
        f"{client['runner']} · {client['model']} · {client['vocabulary_release']}", "",
        f"Server-side chat is {chat}.", "",
        "| Split | Runs recorded / planned | Successful runs | Scenarios passing a strict majority of planned repetitions | Median calls | Median input tokens | Median output tokens | Median wall s | Schema rejections | Application errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, held_out in (("Tuning", False), ("Held-out", True)):
        subset = [case for case in cases if case["held_out"] == held_out]
        attempts = [row for case in subset for row in grouped[case["id"]]]
        passed = sum(sum(row["success"] for row in grouped[case["id"]]) > reps / 2 for case in subset)
        count = sum(row["success"] for row in attempts)
        errors = [sum(row[key] for row in attempts) for key in ("schema_rejections", "application_errors")]
        medians = cells(attempts, ["calls", "input_tokens", "output_tokens", "wall_seconds"])
        report.append(
            f"| {label} | {len(attempts)}/{len(subset) * reps} | {count} | {passed}/{len(subset)} | "
            f"{medians} | {errors[0]} | {errors[1]} |"
        )
    for label, held_out in (("Tuning", False), ("Held-out", True)):
        report.extend([
            "", f"## {label}", "",
            "| Scenario | Successful / recorded | Tool choice | Answer agreement / planned | Median set precision / recall | Failures |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for case in cases:
            if case["held_out"] != held_out:
                continue
            group = grouped[case["id"]]
            successes = sum(row["success"] for row in group)
            choices = [row["tool_selection"] for row in group if row["tool_selection"] is not None]
            agreement = Counter(row["answer_signature"] for row in group if row["answer_signature"])
            reasons = Counter(row["failure"] for row in group if row["failure"])
            if len(group) < reps:
                reasons["unattempted or incomplete"] = reps - len(group)
            detail = ", ".join(f"{' '.join(reason.split())} ({count})" for reason, count in reasons.items())
            detail = detail.replace("|", r"\|") or "—"
            scores = cells(group, ["set_precision", "set_recall"]).replace(" | ", " / ")
            choice = f"{sum(choices)}/{len(choices)}" if choices else "—"
            report.append(
                f"| {case['id']} | {successes}/{len(group)} | {choice} | "
                f"{max(agreement.values(), default=0)}/{reps} | {scores} | {detail} |"
            )
    if skipped:
        report.extend(["", "## Skipped", "", "These scenarios need vocabularies that are not loaded.", ""])
        report.extend(f"- {case_id}: {', '.join(missing)}" for case_id, missing in skipped.items())
    return "\n".join(report) + "\n"


def score_set(output: Path, oracle_path: Path | None = None) -> str:
    snapshot = output / "oracle.json"
    if oracle_path is None and not snapshot.exists():
        raise ValueError(f"{output} has no oracle.json; supply one with --oracle")
    oracle = read_json(oracle_path or snapshot)
    client = read_json(output / "client.json")
    ensure_release(client, oracle)
    cases = read_json(output / "scenarios.json")
    missing = {case["id"] for case in cases} - set(oracle["answers"])
    if missing:
        raise ValueError(f"oracle has no answers for {', '.join(sorted(missing))}")
    rows = []
    for case in cases:
        for repetition in range(1, client["reps"] + 1):
            path = output / case["id"] / f"rep-{repetition}" / "run.json"
            if path.exists():
                run = read_json(path)
                rows.append(score_run(case, oracle["answers"][case["id"]], run))
    write_json(snapshot, oracle)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    report = summary(client, cases, rows, oracle.get("skipped"))
    (output / "summary.md").write_text(report, encoding="utf-8")
    return report


def read_scores(output: Path, expected: set[tuple[str, int]]) -> list[dict[str, Any]]:
    with (output / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = [
            {"scenario": row["scenario"], "repetition": int(row["repetition"]),
             "success": row["success"] == "True", "calls": int(row["calls"]),
             "total_tokens": int(row["total_tokens"]) if row["total_tokens"] else None}
            for row in csv.DictReader(stream)
        ]
    keys = {(row["scenario"], row["repetition"]) for row in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"{output}: comparison requires a scored run for every planned repetition")
    return rows


def increase_over_ten_percent(before: float | None, after: float | None) -> bool:
    return before is not None and after is not None and after * 10 > before * 11


def compare_sets(baseline: Path, candidate: Path) -> tuple[str, bool]:
    before, after = (read_json(path / "client.json") for path in (baseline, candidate))
    warnings = check_comparable_settings(before, after)
    surfaces = [sorted(read_json(path / "server.json")["tools"]) for path in (baseline, candidate)]
    if surfaces[0] != surfaces[1]:
        changed = sorted(set(surfaces[0]) ^ set(surfaces[1]))
        raise ValueError(f"the advertised tools differ: {', '.join(changed)}")
    first, second = (read_json(path / "scenarios.json") for path in (baseline, candidate))
    if first != second or read_json(baseline / "oracle.json") != read_json(candidate / "oracle.json"):
        raise ValueError("comparison requires the same scenarios and oracle")
    planned = {(case["id"], rep) for case in first for rep in range(1, before["reps"] + 1)}
    old, new = (read_scores(path, planned) for path in (baseline, candidate))
    old_tokens, new_tokens = (summarize_metric(rows, "total_tokens") for rows in (old, new))
    old_calls, new_calls = (summarize_metric(rows, "calls") for rows in (old, new))
    old_passing, new_passing = passing_scenarios(old), passing_scenarios(new)
    old_success, new_success = len(old_passing), len(new_passing)
    lost, gained = sorted(old_passing - new_passing), sorted(new_passing - old_passing)
    success_drop = bool(lost)
    calls_rise = increase_over_ten_percent(old_calls, new_calls)
    tokens_rise = increase_over_ten_percent(old_tokens, new_tokens)
    regressed = success_drop or calls_rise or tokens_rise
    report = [
        "# Agent matrix comparison", "",
        "**Regression detected.**" if regressed else "**No regression detected.**", "",
        "| Metric | Baseline | Candidate | Regression |",
        "|---|---:|---:|---|",
        f"| Scenarios passing a majority of repetitions | {old_success} | {new_success} | {'yes' if success_drop else 'no'} |",
        f"| Median calls per run | {old_calls} | {new_calls} | {'yes' if calls_rise else 'no'} |",
        f"| Median tokens per run | {old_tokens if old_tokens is not None else '—'} | "
        f"{new_tokens if new_tokens is not None else '—'} | "
        f"{'unavailable' if None in (old_tokens, new_tokens) else ('yes' if tokens_rise else 'no')} |",
    ]
    if lost:
        report.extend(["", f"No longer passing: {', '.join(lost)}."])
    if gained:
        report.extend(["", f"Now passing: {', '.join(gained)}."])
    report.extend(["", "Smaller differences are noise at this sample size."])
    for warning in warnings:
        report.extend(["", warning])
    token_counts = [sum(row["total_tokens"] is not None for row in rows) for rows in (old, new)]
    if token_counts != [len(planned), len(planned)]:
        report.extend(["", f"Token coverage was {token_counts[0]}/{len(planned)} for the baseline "
                       f"and {token_counts[1]}/{len(planned)} for the candidate."])
    return "\n".join(report) + "\n", regressed
