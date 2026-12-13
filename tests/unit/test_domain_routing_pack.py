"""The domain-routing knowledge pack states one domain → CDM table mapping."""

from __future__ import annotations

import re
from importlib.resources import files

import yaml

ROUTING_PACK = (
    files("groundworkers") / "knowledge" / "packs" / "core" / "domain-routing"
)


def _rules_table() -> dict[str, str]:
    rules = yaml.safe_load((ROUTING_PACK / "rules.yaml").read_text(encoding="utf-8"))
    return rules["domain_to_table"]


def test_guidance_table_matches_the_rules() -> None:
    guidance = (ROUTING_PACK / "guidance.md").read_text(encoding="utf-8")
    section = guidance.split("## Domain → CDM table mapping", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (\w[\w ]*?) \| ([A-Z_]+) \|$", section, re.MULTILINE)

    assert dict(rows) == _rules_table()
