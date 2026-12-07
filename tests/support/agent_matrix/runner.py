from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .common import PROMPT, REPO_ROOT, utc_now, write_json
from .oracle import build_oracle

# Dated models and a fixed provider, so the model cannot change between a baseline and
# its comparison run. A local model has no default; name it with --api and --model.
DEFAULT_MODELS = {
    "claude": "claude-haiku-5-5",
    "openrouter": "qwen/qwen3.8-27b-20260814",
}
OPENROUTER_PROVIDER = "wafer/fp8"
OPENROUTER_API = "https://openrouter.ai/api/v1"
TURN_CAP = 30
MCP_READ_TIMEOUT = 90
STARTUP_TIMEOUT = 240
# A local model on one GPU spends most of a turn reading the ~10k-token tool list.
REQUEST_TIMEOUT = {"local": 600, "openrouter": 90}
WALL_TIMEOUT = {"claude": 240, "local": 1800, "openrouter": 300}
LOCAL_SAMPLING = {"temperature": 0, "max_tokens": 16384}
CLAUDE_SETTINGS = {"autoMemoryEnabled": False, "disableAllHooks": True}


class RunFailure(RuntimeError):
    def __init__(self, reason: str, *, stop_arm: bool = False) -> None:
        super().__init__(reason)
        self.stop_arm = stop_arm


def server_command(config: Path) -> list[str]:
    return [sys.executable, "-m", "groundworkers.server", "--transport", "stdio",
            "--config-path", str(config)]


@asynccontextmanager
async def mcp_session(config: Path, stderr: TextIO) -> AsyncIterator[ClientSession]:
    command, *args = server_command(config)
    params = StdioServerParameters(command=command, args=args, env=dict(os.environ))
    async with (
        stdio_client(params, errlog=stderr) as (read, write),
        ClientSession(read, write, read_timeout_seconds=timedelta(seconds=MCP_READ_TIMEOUT)) as session,
    ):
        yield session


def mcp_text(result: dict[str, Any]) -> str:
    return "".join(
        part["text"] for part in result.get("content", []) if part.get("type") == "text"
    )


def tool_content(result: dict[str, Any]) -> str:
    if any(part.get("type") != "text" for part in result.get("content", [])):
        return json.dumps(result, ensure_ascii=False)
    return mcp_text(result)


def tool_outcome(result: dict[str, Any]) -> str:
    text = mcp_text(result)
    if result.get("isError"):
        if text.startswith("Input validation error:"):
            return "schema_rejection"
        return "application_error"
    body = result.get("structuredContent")
    if not isinstance(body, dict):
        try:
            body = json.loads(text)
        except ValueError:
            body = None
    if isinstance(body, dict) and body.get("error") is True:
        return "application_error"
    return "ok"


def complete_call(call: dict[str, Any], result: dict[str, Any], ended: float) -> None:
    text = tool_content(result)
    call.update(
        result=result,
        bytes=len(text.encode("utf-8")),
        seconds=round(ended - call["started"], 6),
        ended=ended,
        outcome=tool_outcome(result),
    )


def append_event(log: TextIO, value: dict[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False), file=log, flush=True)


def read_events(path: Path) -> Iterator[dict[str, Any]]:
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A timed-out child can leave a partial final line.
                    continue


async def inspect_server(config: Path, directory: Path) -> dict[str, Any]:
    with (directory / "server-stderr.log").open("w", encoding="utf-8") as log:
        async with asyncio.timeout(STARTUP_TIMEOUT), mcp_session(config, log) as session:
            initialized = await session.initialize()
            tools = [tool.name for tool in (await session.list_tools()).tools]
            result = (await session.call_tool("system_status")).model_dump(
                mode="json", by_alias=True, exclude_none=True
            )
            if tool_outcome(result) != "ok":
                raise RunFailure("system_status failed")
            status = json.loads(mcp_text(result))
            return {
                "status": status, "tools": tools, "instructions": initialized.instructions,
                "server_info": initialized.serverInfo.model_dump(mode="json", by_alias=True),
            }


async def ask_model(
    client: httpx.AsyncClient, api: str, body: dict[str, Any], log: TextIO
) -> dict[str, Any]:
    response = await client.post(f"{api.rstrip('/')}/chat/completions", json=body)
    if response.is_error:
        append_event(log, {"event": "http_error", "status": response.status_code,
                           "body": response.text})
        detail = response.text
        if "context" in detail.lower() and any(
            word in detail.lower() for word in ("exceed", "maximum", "too long")
        ):
            raise RunFailure("model context limit exceeded")
        raise RunFailure(
            f"model HTTP {response.status_code}",
            stop_arm=response.status_code in {401, 402, 403, 404},
        )
    payload = response.json()
    append_event(log, {"event": "completion", "response": payload})
    if error := payload.get("error"):
        raise RunFailure(f"model response error: {error.get('message', error)}")
    return payload


async def local_tool(
    session: ClientSession, invocation: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    function = invocation["function"]
    name, raw = function["name"], function["arguments"]
    call = {"tool": name, "arguments": raw, "started": time.perf_counter()}
    record["calls"].append(call)
    try:
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
    except ValueError as exc:
        result = {"isError": True, "content": [
            {"type": "text", "text": f"Input validation error: {exc}"}
        ]}
    else:
        call["arguments"] = args
        response = await session.call_tool(name, args)
        result = response.model_dump(mode="json", by_alias=True, exclude_none=True)
    complete_call(call, result, time.perf_counter())
    return {"role": "tool", "tool_call_id": invocation["id"], "content": tool_content(result)}


def accumulate_usage(record: dict[str, Any], usage: dict[str, Any] | None) -> None:
    for key in ("prompt_tokens", "completion_tokens"):
        if usage is not None and isinstance(usage.get(key), int):
            record["usage"][key] = record["usage"].get(key, 0) + usage[key]
        else:
            record["missing_usage"].add(key)


async def local_loop(
    session: ClientSession, log: TextIO, record: dict[str, Any], client: dict[str, Any]
) -> None:
    initialized = await session.initialize()
    listed = await session.list_tools()
    tools = [
        {"type": "function", "function": {
            "name": tool.name, "description": tool.description or "",
            "parameters": tool.inputSchema,
        }}
        for tool in listed.tools
    ]
    system = PROMPT
    if initialized.instructions:
        system += "\n\n" + initialized.instructions
    messages = [{"role": "system", "content": system}, {"role": "user", "content": record["task"]}]
    append_event(log, {"event": "start", "messages": messages, "tools": tools,
                       "server_instructions": initialized.instructions})
    headers = {}
    routing = {}
    if client.get("runner") == "openrouter":
        headers["Authorization"] = f"Bearer {os.environ['OPENROUTER_API_KEY']}"
        routing["provider"] = client["provider"]
    async with httpx.AsyncClient(
        timeout=client["request_timeout_seconds"], trust_env=False, headers=headers,
    ) as http:
        for _ in range(TURN_CAP):
            payload = await ask_model(http, client["api"], {
                "model": client["model"], "messages": messages, "tools": tools,
                "tool_choice": "auto", **LOCAL_SAMPLING, **routing,
            }, log)
            accumulate_usage(record, payload.get("usage"))
            choice = payload["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "length":
                record["final_answer"] = message.get("content")
                raise RunFailure("model output limit reached")
            invocations = message.get("tool_calls") or []
            if not invocations:
                record["final_answer"] = message.get("content")
                return
            assistant = {"role": "assistant", "content": message.get("content"),
                         "tool_calls": invocations}
            if routing and message.get("reasoning_details") is not None:
                assistant["reasoning_details"] = message["reasoning_details"]
            messages.append(assistant)
            for invocation in invocations:
                result = await local_tool(session, invocation, record)
                append_event(log, {"event": "tool_result", "message": result})
                messages.append(result)
    raise RunFailure("model turn limit reached")


async def run_local(
    config: Path, directory: Path, record: dict[str, Any], client: dict[str, Any]
) -> None:
    with (
        (directory / "server-stderr.log").open("w", encoding="utf-8") as stderr,
        (directory / "transcript.jsonl").open("w", encoding="utf-8") as transcript,
    ):
        async with mcp_session(config, stderr) as session:
            await local_loop(session, transcript, record, client)


def claude_flags(client: dict[str, Any], mcp_config: str) -> list[str]:
    return [
        "-p", "--output-format", "stream-json", "--verbose",
        "--model", client["model"], "--effort", client["effort"], "--system-prompt", PROMPT,
        "--tools", "", "--strict-mcp-config", "--mcp-config", mcp_config,
        "--setting-sources", "", "--settings", json.dumps(CLAUDE_SETTINGS),
        "--allowedTools", "mcp__groundworkers__*", "--permission-mode", "dontAsk",
        "--no-session-persistence", "--disable-slash-commands", "--no-chrome",
    ]


def read_wire(directory: Path, record: dict[str, Any]) -> None:
    pending = {}
    for event in read_events(directory / "mcp.jsonl"):
        message = event["message"]
        if event["direction"] == "request" and message.get("method") == "tools/call":
            params = message["params"]
            call = {"tool": params["name"], "arguments": params.get("arguments", {}),
                    "started": event["at"]}
            pending[message["id"]] = call
            record["calls"].append(call)
        elif event["direction"] == "response" and (call := pending.pop(message.get("id"), None)):
            result = message.get("result")
            if result is None:
                error = message.get("error", {})
                result = {"isError": True, "content": [{"type": "text", "text": error.get(
                    "message", "MCP protocol error"
                )}], "rpc_error": error}
            complete_call(call, result, event["at"])


def read_claude(directory: Path, record: dict[str, Any], returncode: int | None) -> None:
    read_wire(directory, record)
    result = next(
        (event for event in read_events(directory / "transcript.jsonl")
         if event.get("type") == "result"), {}
    )
    record["final_answer"] = result.get("result")
    usage = result.get("usage") or {}
    input_keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    if "input_tokens" in usage:
        record["usage"]["prompt_tokens"] = sum(usage.get(key, 0) for key in input_keys)
    if "output_tokens" in usage:
        record["usage"]["completion_tokens"] = usage["output_tokens"]
    if returncode is None:
        return
    if returncode or result.get("is_error") or not result:
        detail = result.get("result") or " ".join(result.get("errors") or [])
        detail = detail or "no successful result event"
        limited = any(term in detail.casefold() for term in (
            "usage limit", "rate limit", "out of extra usage", "out of credits", "not logged in",
        ))
        raise RunFailure(f"Claude Code: {detail}", stop_arm=limited)


async def run_claude(
    config: Path, directory: Path, record: dict[str, Any], client: dict[str, Any]
) -> None:
    command = server_command(config)
    relay = Path(__file__).with_name("relay.py")
    mcp = {"mcpServers": {"groundworkers": {
        "type": "stdio", "command": command[0],
        "args": [str(relay), str(directory / "mcp.jsonl"), *command],
    }}}
    env = {key: value for key, value in os.environ.items() if key not in {
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    }}
    returncode = None
    with (
        tempfile.TemporaryDirectory(prefix="agent-matrix-claude-") as cwd,
        (directory / "transcript.jsonl").open("wb") as transcript,
        (directory / "stderr.log").open("wb") as stderr,
    ):
        process = await asyncio.create_subprocess_exec(
            "claude", *claude_flags(client, json.dumps(mcp)), cwd=cwd, env=env,
            stdin=subprocess.PIPE, stdout=transcript, stderr=stderr, start_new_session=True,
        )
        try:
            await process.communicate(record["task"].encode("utf-8"))
            returncode = process.returncode
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            read_claude(directory, record, returncode)


def redacted_config(config: Path) -> dict[str, Any]:
    settings = tomllib.loads(config.read_text(encoding="utf-8"))
    tools = settings["tools"]["groundworkers"]
    models = settings.get("models", {})
    return {
        "path": "<redacted>",
        "groundworkers": {
            key: "<redacted>" if any(term in key for term in (
                "path", "root", "token", "secret", "password", "key", "url"
            )) else value
            for key, value in tools.items()
        },
        "models": {
            name: {key: settings[key] for key in ("model", "provider") if key in settings}
            for name, settings in models.items()
            if name in {tools.get("embedding_model_name"), tools.get("llm_model_name")}
        },
    }


async def run_one(
    output: Path, config: Path, client: dict[str, Any], case: dict[str, Any], rep: int
) -> tuple[bool, bool]:
    directory = output / case["id"] / f"rep-{rep}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f"{client['runner']} {case['id']} rep {rep} ...", file=sys.stderr, flush=True)
    record: dict[str, Any] = {
        "scenario": case["id"], "repetition": rep, "task": case["task"], "started": utc_now().isoformat(),
        "calls": [], "usage": {}, "missing_usage": set(), "final_answer": None, "failure": None,
    }
    write_json(directory / "input.json", {"task": case["task"], "system_prompt": PROMPT})
    started = time.perf_counter()
    stop = False
    transport_failure = False
    try:
        async with asyncio.timeout(client["wall_timeout_seconds"]):
            runner = run_claude if client["runner"] == "claude" else run_local
            await runner(config, directory, record, client)
    except asyncio.CancelledError:
        record["failure"] = "run interrupted"
        raise
    except TimeoutError:
        record["failure"] = "run wall-time limit reached"
    except RunFailure as exc:
        record["failure"] = str(exc)
        stop = exc.stop_arm
    except Exception as exc:
        while isinstance(exc, ExceptionGroup) and exc.exceptions:
            exc = exc.exceptions[0]
        if isinstance(exc, httpx.TimeoutException):
            record["failure"] = "model request timed out"
        elif isinstance(exc, httpx.ConnectError):
            record["failure"] = "model endpoint unreachable"
        else:
            record["failure"] = f"{type(exc).__name__}: {exc}"
        transport_failure = isinstance(
            exc, (httpx.TimeoutException, httpx.ConnectError)
        )
    finally:
        record["wall_seconds"] = round(time.perf_counter() - started, 3)
        for key in record.pop("missing_usage"):
            record["usage"].pop(key, None)
        write_json(directory / "run.json", record)
    return stop, transport_failure


async def run_repetitions(
    output: Path, config: Path, cases: list[dict[str, Any]], client: dict[str, Any]
) -> None:
    jobs = iter((case, rep) for rep in range(1, client["reps"] + 1) for case in cases)
    stopped = False
    consecutive_transport_failures = 0

    async def worker() -> None:
        nonlocal stopped, consecutive_transport_failures
        while not stopped and (job := next(jobs, None)) is not None:
            fatal, transport_failure = await run_one(output, config, client, *job)
            consecutive_transport_failures = (
                consecutive_transport_failures + 1 if transport_failure else 0
            )
            stopped |= fatal or consecutive_transport_failures >= 3

    await asyncio.gather(*(worker() for _ in range(client["jobs"])))
    if stopped:
        (output / "stopped.txt").write_text(
            "A model error or repeated model request timeouts stopped scheduling. "
            "See the run failures for details.\n",
            encoding="utf-8",
        )


async def run_set(args: Any, config: Path, cases: list[dict[str, Any]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    client: dict[str, Any] = {
        "runner": args.arm, "model": args.model or DEFAULT_MODELS[args.arm],
        "effort": args.effort if args.arm == "claude" else None,
        "groundworkers_version": version("groundworkers"),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip(),
        "date": utc_now().isoformat(), "server_config": redacted_config(config),
        "wall_timeout_seconds": args.wall_timeout or WALL_TIMEOUT[args.arm],
        "reps": args.reps, "jobs": args.jobs,
        "system_prompt": PROMPT,
    }
    if args.arm == "claude":
        client["flags"] = claude_flags(client, "<groundworkers stdio relay>")
        client["claude_version"] = subprocess.check_output(["claude", "--version"], text=True).strip()
    else:
        api = OPENROUTER_API if args.arm == "openrouter" else args.api
        client.update(api=api, sampling=LOCAL_SAMPLING, turn_cap=TURN_CAP,
                      request_timeout_seconds=args.request_timeout or REQUEST_TIMEOUT[args.arm])
    if args.arm == "openrouter":
        client["provider"] = {"only": [args.provider or OPENROUTER_PROVIDER], "allow_fallbacks": False}
    write_json(output / "client.json", client)
    try:
        server = await inspect_server(config, output)
        write_json(output / "server.json", server)
        oracle = build_oracle(config, cases)
        write_json(output / "oracle.json", oracle)
        for case_id, missing in oracle["skipped"].items():
            print(f"Skipping {case_id}: {', '.join(missing)} not loaded", flush=True)
        cases = [case for case in cases if case["id"] in oracle["answers"]]
        write_json(output / "scenarios.json", cases)
        status = server["status"]
        reported = status.get("vocabulary_release") or status.get("vocabulary_version")
        if reported and reported != oracle["vocabulary_release"]:
            raise ValueError(
                f"server reports vocabulary {reported!r}, "
                f"configured vocabulary table has {oracle['vocabulary_release']!r}"
            )
        client["vocabulary_release"] = oracle["vocabulary_release"]
    except Exception as exc:
        (output / "stopped.txt").write_text(
            f"Server preflight failed: {exc}\n", encoding="utf-8"
        )
        raise
    write_json(output / "client.json", client)
    await run_repetitions(output, config, cases, client)
