from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .common import REPO_ROOT, SCENARIOS, load_scenarios, read_json, utc_now, write_json


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Evaluate agents using the Groundworkers MCP server.")
    commands = result.add_subparsers(dest="command", required=True)
    oracle = commands.add_parser(
        "oracle", help="Show the answers computed from the configured vocabulary."
    )
    run = commands.add_parser("run", help="Record a new run set.")
    for command in (oracle, run):
        command.add_argument("--scenarios", type=Path, default=SCENARIOS)
        command.add_argument("--config-path", type=Path, help="Defaults to GROUNDWORKERS_CONFIG_PATH.")
    oracle.add_argument("--output", type=Path, help="Write the answers here instead of printing them.")
    run.add_argument("--arm", choices=("claude", "local", "openrouter"), required=True)
    run.add_argument("--only", nargs="+", metavar="ID", help="Run the listed scenario IDs.")
    run.add_argument("--reps", type=positive_int, default=3)
    run.add_argument("--jobs", type=positive_int, help="Defaults to 1 for local or 3 for hosted models.")
    run.add_argument("--request-timeout", type=positive_int, metavar="SECONDS",
                     help="HTTP request timeout. Defaults to 600 for local or 90 for OpenRouter.")
    run.add_argument("--wall-timeout", type=positive_int, metavar="SECONDS",
                     help="Defaults to 240 for Claude, 1800 for local, or 300 for OpenRouter.")
    run.add_argument("--model")
    run.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    run.add_argument("--api", help="OpenAI-compatible API URL of a local model. Required for local.")
    run.add_argument("--provider", help="OpenRouter provider slug. Defaults to wafer/fp8.")
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--score", action="store_true", help="Score the new run set.")
    score = commands.add_parser("score", help="Score an existing run set.")
    score.add_argument("run_set", type=Path)
    score.add_argument("--oracle", type=Path)
    compare = commands.add_parser("compare", help="Compare two compatible scored run sets.")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    return result


def config_path(args: argparse.Namespace) -> Path:
    config = args.config_path or os.environ.get("GROUNDWORKERS_CONFIG_PATH")
    if config is None:
        raise ValueError("set GROUNDWORKERS_CONFIG_PATH or supply --config-path")
    config = Path(config).expanduser().resolve()
    if not config.is_file():
        raise ValueError(f"config does not exist: {config}")
    return config


def validate_run_options(args: argparse.Namespace) -> None:
    if args.api and args.arm != "local":
        raise ValueError("--api is only available for the local arm")
    if args.arm == "local" and not (args.api and args.model):
        raise ValueError("the local arm needs --api and --model")
    if args.provider and args.arm != "openrouter":
        raise ValueError("--provider is only available for the OpenRouter arm")
    if args.arm == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("set OPENROUTER_API_KEY to run the OpenRouter arm")


def run(args: argparse.Namespace) -> None:
    from .runner import run_set

    validate_run_options(args)
    cases = load_scenarios(args.scenarios)
    if args.only:
        unknown = set(args.only) - {case["id"] for case in cases}
        if unknown:
            raise ValueError(f"unknown scenario IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.only]
    stamp = utc_now().strftime("%Y%m%dT%H%M%S.%fZ")
    output = (args.output_dir or REPO_ROOT / "evaluation" / "agent-matrix" / stamp).resolve()
    args.jobs = args.jobs or (1 if args.arm == "local" else 3)
    config = config_path(args)
    print(f"Run set: {output}", flush=True)
    try:
        asyncio.run(run_set(args, config, cases, output))
    except KeyboardInterrupt:
        (output / "stopped.txt").write_text("Run set interrupted.\n", encoding="utf-8")
        metadata = output / "client.json"
        if not metadata.exists() or not read_json(metadata).get("vocabulary_release"):
            raise RuntimeError(f"arm stopped before server preflight completed: {output}") from None
    if args.score:
        from .score import score_set

        print(score_set(output), end="")
    if (output / "stopped.txt").exists():
        raise RuntimeError(f"arm stopped early; see {output / 'stopped.txt'}")


def main() -> int:
    cli = parser()
    args = cli.parse_args()
    try:
        match args.command:
            case "oracle":
                from .oracle import build_oracle

                oracle = build_oracle(config_path(args), load_scenarios(args.scenarios))
                if args.output:
                    write_json(args.output, oracle)
                    print(f"{args.output}: {len(oracle['answers'])} answers for "
                          f"{oracle['vocabulary_release']}")
                    for case_id, missing in oracle["skipped"].items():
                        print(f"Skipped {case_id}: {', '.join(missing)} not loaded")
                else:
                    print(json.dumps(oracle, indent=2))
            case "run":
                run(args)
            case "score":
                from .score import score_set

                print(score_set(args.run_set, args.oracle), end="")
            case "compare":
                from .score import compare_sets

                report, regressed = compare_sets(args.baseline, args.candidate)
                print(report, end="")
                return int(regressed)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"agent matrix: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
