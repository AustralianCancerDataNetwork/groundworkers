from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

import pytest

from groundworkers.services.knowledge import KnowledgeCatalogue

_CONCEPT_REF = re.compile(r"(?<![\w.,/-])(\d{6,9})(?![\w,]|\.\d)(?:\s*\(([^)]{2,120})\))?")
_EXEMPT = re.compile(
    r"non-?standard|not (a )?standard|deprecated|invalid|retired|instead of|rather than|do not use|don't use|never use|wrong",
    re.IGNORECASE,
)


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [part for nested in value.values() for part in _strings(nested)]
    if isinstance(value, list):
        return [part for nested in value for part in _strings(nested)]
    return []


@pytest.mark.integration
def test_every_named_pack_concept_is_standard_and_valid(graph_adapter):
    graph = graph_adapter
    catalogue = KnowledgeCatalogue.with_bundled()
    references: list[tuple[str, int, str | None]] = []
    for manifest in catalogue.all():
        pack = catalogue.get_pack(manifest.name, layer=manifest.layer)
        assert pack is not None
        for text in _strings(asdict(pack)):
            for line in text.splitlines():
                if _EXEMPT.search(line):
                    continue
                for match in _CONCEPT_REF.finditer(line):
                    if match.group(2) or "concept" in line.lower():
                        references.append((manifest.name, int(match.group(1)), match.group(2)))

    offenders = []
    for pack_name, concept_id, written_name in references:
        concept = graph.get_concept(concept_id)
        if concept is None:
            offenders.append(f"{pack_name}: {concept_id} missing from vocabulary")
            continue
        if concept["standard_concept"] is not True or concept["invalid_reason"]:
            offenders.append(f"{pack_name}: {concept_id} is not standard and valid")
        if written_name and written_name.lower() not in concept["concept_name"].lower() and concept["concept_name"].lower() not in written_name.lower():
            offenders.append(f"{pack_name}: {concept_id} name mismatch: {written_name}")
    assert not offenders, "\n".join(sorted(set(offenders)))
