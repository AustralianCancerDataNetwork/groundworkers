"""Run Groundworkers response contracts over stdio MCP.

Usage::

    python -m tests.support.contract_probes --suite fixture
    python -m tests.support.contract_probes --suite full
    python -m tests.support.contract_probes --suite full --only descendants-paged-and-bounded
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from sqlalchemy import Engine

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = Path(__file__).with_suffix("")
SUITES = ("fixture", "full")
CALL_TIMEOUT = timedelta(seconds=300)
PASS, FAIL, INCONCLUSIVE, ERROR = "pass", "fail", "inconclusive", "error"
PENDING, NOW_PASSING = "pending", "now passing"

CheckResult = tuple[str, str]


class Missing(ValueError):
    """A response path did not resolve."""


def _path_value(value: Any, key: str, path: str) -> Any:
    if not isinstance(value, dict) or key not in value:
        raise Missing(f"{path!r} not found (no {key!r})")
    return value[key]


def resolve(document: Any, path: str) -> Any:
    """Resolve a dotted path. Each [] segment flattens its list into the result."""
    values = [document]
    flattened = False
    for token in path.split("."):
        key = token.removesuffix("[]")
        values = [_path_value(value, key, path) for value in values]
        if token.endswith("[]"):
            if any(not isinstance(value, list) for value in values):
                raise Missing(f"{path!r}: {key!r} is not a list")
            values = [item for value in values for item in value]
            flattened = True
    return values if flattened else values[0]


class Oracle:
    """Check ancestry in the configured vocabulary independently of the tool."""

    def __init__(self, config_path: str | None) -> None:
        self.config_path = config_path
        self._engine: Engine | None = None
        self._primary_engine: Engine | None = None
        self._engines: tuple[Engine, ...] = ()

    def _ensure_engines(self) -> None:
        if self._primary_engine is not None and self._engine is not None:
            return
        from groundworkers._env import load_environment

        load_environment()
        from groundworkers.bootstrap import build_app_config

        config = build_app_config(config_path=self.config_path)
        self._primary_engine = config.cdm_engine
        self._engine = config.cdm_vocab_engine
        self._engines = tuple(dict.fromkeys((self._primary_engine, self._engine)))

    def _vocabulary_engine(self) -> Engine:
        self._ensure_engines()
        assert self._engine is not None
        return self._engine

    def _primary_role_engine(self) -> Engine:
        self._ensure_engines()
        assert self._primary_engine is not None
        return self._primary_engine

    def close(self) -> None:
        for engine in self._engines:
            engine.dispose()

    def not_descendants(self, ids: set[int], ancestor: int) -> list[int]:
        from omop_alchemy.cdm.model.vocabulary import Concept_Ancestor
        from sqlalchemy import select

        if not ids:
            return []
        stmt = select(Concept_Ancestor.descendant_concept_id).where(
            Concept_Ancestor.ancestor_concept_id == ancestor,
            Concept_Ancestor.descendant_concept_id.in_(ids),
        )
        with self._vocabulary_engine().connect() as connection:
            return sorted(ids.difference(connection.scalars(stmt)))

    def relationship_total(self, concept_id: int) -> dict[str, int]:
        """Count classified non-METADATA relationship rows in both directions."""
        from omop_alchemy.cdm.model.vocabulary import Concept_Relationship

        relationship_ids = _non_metadata_relationship_ids(self._primary_role_engine())
        engine = self._vocabulary_engine()
        return {
            "outbound": _relationship_row_count(
                engine, Concept_Relationship.concept_id_1, concept_id, relationship_ids
            ),
            "inbound": _relationship_row_count(
                engine, Concept_Relationship.concept_id_2, concept_id, relationship_ids
            ),
        }


class Client:
    def __init__(self, session: ClientSession) -> None:
        self.session = session

    async def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        result = await self.session.call_tool(tool, args)
        seconds = time.perf_counter() - started
        text = "".join(getattr(block, "text", "") for block in result.content)
        try:
            body = json.loads(text)
        except ValueError:
            body = None
        return {
            "text": text,
            "body": body,
            "is_error": bool(result.isError),
            "bytes": len(text.encode("utf-8")),
            "seconds": round(seconds, 3),
        }


def _rejected(response: dict[str, Any]) -> bool:
    body = response["body"]
    return response["is_error"] or (
        isinstance(body, dict) and body.get("error") is True
    )


def _row_field(row: Any, path: str) -> Any:
    try:
        return resolve(row, path)
    except Missing:
        return _ABSENT


_ABSENT = object()


def _non_metadata_relationship_ids(engine: Engine) -> tuple[str, ...]:
    from omop_graph.extensions.relationship_classification import (
        PredicateKind,
        RelationshipMapping,
    )
    from sqlalchemy import select

    statement = select(RelationshipMapping.relationship_id).where(
        RelationshipMapping.predicate_kind != PredicateKind.METADATA
    )
    with engine.connect() as connection:
        return tuple(connection.scalars(statement))


def _relationship_row_count(
    engine: Engine, concept_column: Any, concept_id: int, relationship_ids: tuple[str, ...]
) -> int:
    from omop_alchemy.cdm.model.vocabulary import Concept_Relationship
    from sqlalchemy import func, select

    statement = (
        select(func.count())
        .select_from(Concept_Relationship)
        .where(
            concept_column == concept_id,
            Concept_Relationship.relationship_id.in_(relationship_ids),
        )
    )
    with engine.connect() as connection:
        return int(connection.scalar(statement) or 0)


def _same_value(actual: Any, expected: Any) -> bool:
    """Compare nested response values while keeping booleans distinct from numbers."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_value(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(left, right)
            for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def _response_ids(values: list[Any], path: str) -> set[int]:
    invalid = [
        value
        for value in values
        if isinstance(value, bool) or not isinstance(value, int)
    ]
    if invalid:
        raise ValueError(f"{path} contains non-integer response IDs: {invalid!r}")
    return set(values)


def _check_row(rows: list[Any], spec: dict[str, Any]) -> CheckResult:
    matching = [
        row
        for row in rows
        if all(
            _same_value(_row_field(row, field), value)
            for field, value in spec["where"].items()
        )
    ]
    if not matching:
        return FAIL, f"no row in {spec['path']} matching {spec['where']}"
    for row in matching:
        for field, allowed in spec["any_of_fields"].items():
            value = _row_field(row, field)
            if any(_same_value(value, candidate) for candidate in allowed):
                return PASS, f"{field}={value!r}"
    return FAIL, f"matching rows do not satisfy {spec['any_of_fields']}"


def _check_ids(
    name: str, ids: set[int], spec: dict[str, Any], oracle: Oracle
) -> CheckResult:
    if name == "all_descend_from":
        ancestor = spec["ancestor"]
        outside = oracle.not_descendants(ids, ancestor)
        return (
            FAIL if outside else PASS
        ), f"{len(outside)} of {len(ids)} not under {ancestor}: {outside}"
    expected = set(spec["ids"])
    if name == "ids_equal":
        return (
            PASS if ids == expected else FAIL
        ), f"ids={sorted(ids)} (want {sorted(expected)})"
    if name == "ids_include":
        missing = sorted(expected - ids)
        return (
            FAIL if missing else PASS
        ), f"missing {missing} of {sorted(expected)} ({len(ids)} returned)"
    present = sorted(expected & ids)
    return (FAIL if present else PASS), f"unwanted present: {present}"


def _check_body(
    name: str, spec: dict[str, Any], body: Any, oracle: Oracle
) -> CheckResult:
    if name == "matches_database":
        return _check_matches_database(spec, body, oracle)

    path = spec["path"]
    try:
        value = resolve(body, path)
    except Missing as exc:
        return FAIL, str(exc)

    if name == "equals":
        expected = spec["value"]
        return (
            PASS if _same_value(value, expected) else FAIL
        ), f"{path}={value!r} (want {expected!r})"
    if name == "gte":
        minimum = spec["value"]
        ok = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value >= minimum
        )
        return (PASS if ok else FAIL), f"{path}={value!r} (want >= {minimum})"
    if name == "none_equal":
        hits = [item for item in spec["values"] if item in value]
        return (FAIL, f"found {hits}") if hits else (PASS, f"none of {spec['values']}")
    if name == "row":
        return _check_row(value, spec)
    return _check_ids(name, _response_ids(value, path), spec, oracle)


def _check_matches_database(
    spec: dict[str, Any], body: Any, oracle: Oracle
) -> CheckResult:
    if spec["count"] != "relationship_total":
        raise ValueError(f"unknown database count {spec['count']!r}")
    counts = oracle.relationship_total(spec["concept_id"])
    database_counts = {**counts, "total": counts["outbound"] + counts["inbound"]}
    fields = spec.get(
        "fields",
        {
            "total": "total",
            "outbound": "direction_totals.outbound",
            "inbound": "direction_totals.inbound",
        },
    )
    comparisons = []
    matched = True
    for field, path in fields.items():
        if field not in database_counts:
            raise ValueError(f"unknown relationship count field {field!r}")
        try:
            actual = resolve(body, path)
        except Missing:
            actual = _ABSENT
        expected = database_counts[field]
        matched = matched and _same_value(actual, expected)
        comparisons.append(f"{path}={actual!r} (database {field}={expected})")
    return (PASS if matched else FAIL), "; ".join(comparisons)


def _check_any_of(
    branches: Sequence[Sequence[dict[str, Any]]],
    response: dict[str, Any],
    oracle: Oracle,
) -> CheckResult:
    if not branches or any(not branch for branch in branches):
        raise ValueError("any_of needs at least one check in each branch")
    details = []
    for branch in branches:
        outcomes = [check_call(item, response, oracle) for item in branch]
        detail = "; ".join(message for _, message in outcomes)
        if all(status == PASS for status, _ in outcomes):
            return PASS, detail
        details.append(detail)
    return FAIL, " | ".join(details)


def check_call(
    check: dict[str, Any], response: dict[str, Any], oracle: Oracle
) -> CheckResult:
    ((name, spec),) = check.items()
    rejected = _rejected(response)

    if name == "any_of":
        return _check_any_of(spec, response, oracle)
    if name in {"max_bytes", "max_seconds"}:
        field = name.removeprefix("max_")
        value = response[field]
        return (PASS if value <= spec else FAIL), f"{value} {field} (max {spec})"
    if name == "rejected":
        return (PASS if rejected == spec else FAIL), f"rejected={rejected}"
    if name == "message_contains":
        found = rejected and spec in response["text"]
        return (PASS if found else FAIL), f"error mentions {spec!r}: {found}"
    if name not in {
        "equals",
        "gte",
        "none_equal",
        "row",
        "ids_equal",
        "ids_include",
        "ids_exclude",
        "all_descend_from",
        "matches_database",
    }:
        raise ValueError(f"unknown check {name!r}")
    if rejected:
        return FAIL, f"call was rejected: {response['text'][:200]}"
    if response["body"] is None:
        return FAIL, "response is not JSON"
    return _check_body(name, spec, response["body"], oracle)


async def run_concurrent(probe: dict[str, Any], client: Client) -> list[CheckResult]:
    async with asyncio.TaskGroup() as calls:
        heavy_call = calls.create_task(client.call(**probe["heavy"]))
        await asyncio.sleep(1.0)
        fast_call = calls.create_task(client.call(**probe["fast"]))
    slow, fast = heavy_call.result(), fast_call.result()
    for label, response in (("heavy", slow), ("fast", fast)):
        if _rejected(response):
            return [(FAIL, f"{label} call was rejected: {response['text'][:200]}")]

    checks = []
    for check in probe["checks"]:
        ((name, spec),) = check.items()
        if name == "fast_max_seconds":
            elapsed = fast["seconds"]
            checks.append(
                (
                    PASS if elapsed <= spec else FAIL,
                    f"fast call {elapsed} s (max {spec})",
                )
            )
        elif name == "min_heavy_seconds":
            elapsed = slow["seconds"]
            status = PASS if elapsed >= spec else INCONCLUSIVE
            checks.append(
                (status, f"heavy call {elapsed} s (needs at least {spec} for overlap)")
            )
        else:
            raise ValueError(f"unknown concurrent check {name!r}")
    return checks


async def run_probe(
    probe: dict[str, Any], client: Client, oracle: Oracle
) -> dict[str, Any]:
    result = {"id": probe["id"], "description": probe["description"]}
    try:
        kind = probe.get("kind", "call")
        if kind == "concurrent":
            checks = await run_concurrent(probe, client)
        elif kind == "call":
            response = await client.call(probe["tool"], probe.get("args", {}))
            result["measurement"] = {
                field: response[field] for field in ("bytes", "seconds", "is_error")
            }
            checks = [check_call(check, response, oracle) for check in probe["checks"]]
        else:
            raise ValueError(f"unknown probe kind {kind!r}")
    except Exception as exc:
        checks = [(ERROR, repr(exc))]

    statuses = {status for status, _ in checks}
    status = next((s for s in (ERROR, FAIL, INCONCLUSIVE) if s in statuses), PASS)
    if reason := probe.get("pending"):
        result["pending"] = reason
        status = {PASS: NOW_PASSING, FAIL: PENDING}.get(status, status)
    return {**result, "status": status, "checks": checks}


async def run_all(
    probes: list[dict[str, Any]],
    *,
    no_network: bool = False,
    allow_hosts: list[str] | None = None,
    network_log: Path | None = None,
) -> list[dict[str, Any]]:
    config_path = os.getenv("GROUNDWORKERS_CONFIG_PATH") or os.getenv(
        "GROUNDWORKERS_CONFIG"
    )
    args = ["-m", "groundworkers.server", "--transport", "stdio"]
    if config_path:
        args.extend(["--config-path", config_path])
    environment = dict(os.environ)
    if no_network:
        if network_log is None:
            raise ValueError("network_log is required for guarded runs")
        args = ["-m", "tests.support.contract_probe_server", *args[2:]]
        environment["GROUNDWORKERS_NETWORK_LOG"] = str(network_log)
        environment["GROUNDWORKERS_NETWORK_ALLOW"] = ",".join(allow_hosts or [])
    params = StdioServerParameters(command=sys.executable, args=args, env=environment)
    oracle = Oracle(config_path)
    try:
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write, read_timeout_seconds=CALL_TIMEOUT) as session,
        ):
            await session.initialize()
            client = Client(session)
            results = []
            for probe in probes:
                print(f"{probe['id']} ...", file=sys.stderr, flush=True)
                results.append(await run_probe(probe, client, oracle))
            return results
    finally:
        oracle.close()


def _table_cell(value: str) -> str:
    return " ".join(value.splitlines()).replace("|", r"\|")


def summary_markdown(results: list[dict[str, Any]], suite: str) -> str:
    statuses = (PASS, FAIL, PENDING, NOW_PASSING, INCONCLUSIVE, ERROR)
    counts = " · ".join(
        f"{status}: {sum(r['status'] == status for r in results)}"
        for status in statuses
    )
    lines = [
        f"# Contract probes · {suite}",
        "",
        counts,
        "",
        "| Probe | Status | Size / time | Contract | Checks |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        measurement = result.get("measurement")
        size = (
            f"{measurement['bytes']:,} B · {measurement['seconds']} s"
            if measurement
            else ""
        )
        details = [f"{status}: {detail}"[:300] for status, detail in result["checks"]]
        if reason := result.get("pending"):
            details.insert(0, f"Pending reason: {reason}")
        cells = (
            result["id"],
            result["status"],
            size,
            result["description"],
            "<br>".join(details),
        )
        lines.append("| " + " | ".join(map(_table_cell, cells)) + " |")
    return "\n".join(lines) + "\n"


def load_probes(suite: str, only: list[str] | None = None) -> list[dict[str, Any]]:
    probes = yaml.safe_load((SUITE_DIR / f"{suite}.yaml").read_text(encoding="utf-8"))[
        "probes"
    ]
    ids = set()
    for probe in probes:
        probe_id = probe["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", probe_id) or probe_id in ids:
            raise ValueError(f"invalid or duplicate probe ID: {probe_id!r}")
        if not probe["checks"]:
            raise ValueError(f"probe {probe_id!r} needs at least one check")
        ids.add(probe_id)
    if not probes:
        raise ValueError(f"suite {suite!r} has no probes")
    if only and (unknown := set(only) - ids):
        raise ValueError(
            f"unknown probe IDs in {suite!r}: {', '.join(sorted(unknown))}"
        )
    return [probe for probe in probes if not only or probe["id"] in only]


def _run_session(
    probes: list[dict[str, Any]], args: argparse.Namespace, network_log: Path | None
) -> tuple[list[dict[str, Any]], str | None]:
    """Run the probes, reporting a failed server session instead of raising."""
    try:
        results = asyncio.run(
            run_all(
                probes,
                no_network=args.no_network,
                allow_hosts=args.allow_host,
                network_log=network_log,
            )
        )
    except Exception as exc:
        while isinstance(exc, ExceptionGroup) and exc.exceptions:
            exc = exc.exceptions[0]
        return [], f"{type(exc).__name__}: {exc}"
    return results, None


def _read_blocked_attempts(network_log: Path) -> list[dict[str, Any]]:
    if not network_log.exists():
        return []
    lines = network_log.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _network_section(blocked: list[dict[str, Any]]) -> str:
    section = f"\n## Network\n\nBlocked attempts: {len(blocked)}\n"
    if blocked:
        section += "\n"
    for attempt in blocked:
        section += f"- `{attempt['api']}` to `{attempt['host']}:{attempt['port']}`\n"
        section += f"  Source: `{' → '.join(attempt['stack'])}`\n"
    return section


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", required=True, choices=SUITES)
    parser.add_argument("--only", nargs="+", help="Run only these probe IDs.")
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Block and report outbound Python socket connections.",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST[:PORT]",
        help="Allow an additional hostname or host and port.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write the Markdown summary and per-probe JSON here.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        probes = load_probes(args.suite, args.only)
    except ValueError as exc:
        parser.error(str(exc))

    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (
        args.output_dir
        or REPO_ROOT / "evaluation" / "contract-probes" / f"{started}-{args.suite}"
    )
    network_log = output / "network.jsonl" if args.no_network else None
    if network_log:
        output.mkdir(parents=True, exist_ok=True)
        network_log.unlink(missing_ok=True)
    results, session_error = _run_session(probes, args, network_log)
    summary = summary_markdown(results, args.suite)
    if session_error:
        summary += f"\n## Session\n\nThe server session failed: {session_error}\n"
    blocked = []
    if network_log:
        blocked = _read_blocked_attempts(network_log)
        guard = {"enabled": True, "allowlist": args.allow_host}
        for result in results:
            result["network_guard"] = guard
        summary += _network_section(blocked)
        _write_json(output / "network.json", {**guard, "blocked": blocked})
    output.mkdir(parents=True, exist_ok=True)
    for result in results:
        _write_json(output / f"{result['id']}.json", result)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"Results: {output}")
    failed = any(
        result["status"] not in {PASS, PENDING, NOW_PASSING} for result in results
    )
    return int(failed or bool(blocked) or bool(session_error))


if __name__ == "__main__":
    sys.exit(main())
