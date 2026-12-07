from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = Path(__file__).with_name("scenarios.yaml")
PROMPT = """Use Groundworkers to verify answers about the configured OMOP vocabulary.
Return a final JSON object with keys status, concept_ids, and answer.
Use status "ok", "ambiguous", or "no_match". Put any reported OMOP concept IDs in concept_ids as integers.
Use answer for a boolean or count, and null otherwise. Use an empty concept_ids list when reporting no concepts.
If the task asks for a single concept, report a unique match only when the evidence supports it."""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def utc_now() -> datetime:
    return datetime.now(UTC)


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))["scenarios"]
    ids = [case["id"] for case in cases]
    if not ids or len(set(ids)) != len(ids) or not all(
        re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case_id) for case_id in ids
    ):
        raise ValueError("scenario IDs must be unique nonempty slugs")
    return cases
