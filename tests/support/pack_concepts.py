"""Committed snapshot of concept references in bundled knowledge packs.

Usage::

    python -m tests.support.pack_concepts --write  # refresh from a released vocabulary
    python -m tests.support.pack_concepts --check  # compare the live vocabulary
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa

from groundworkers.services.knowledge import KnowledgeCatalogue
from tests.support.integration import load_graph_adapter

SCHEMA = "groundworkers.pack-concepts/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = REPO_ROOT / "tests" / "support" / "pack_concepts.json"
REGENERATE_COMMAND = "python -m tests.support.pack_concepts --write"

_CONCEPT_REF = re.compile(
    r"(?<![\w.,/-])(\d{6,9})(?![\w,]|\.\d)(?:\s*\(([^)]{2,120})\))?"
)
_EXEMPT = re.compile(
    r"non-?standard|not (a )?standard|deprecated|invalid|retired|instead of|rather than|do not use|don't use|never use|wrong",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PackConceptReference:
    pack_name: str
    concept_id: int
    written_name: str | None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [part for nested in value.values() for part in _strings(nested)]
    if isinstance(value, list):
        return [part for nested in value for part in _strings(nested)]
    return []


def pack_concept_references(
    catalogue: KnowledgeCatalogue | None = None,
) -> list[PackConceptReference]:
    """Extract named concept references from every bundled knowledge pack."""
    catalogue = catalogue or KnowledgeCatalogue.with_bundled()
    references: list[PackConceptReference] = []
    for manifest in catalogue.all():
        pack = catalogue.get_pack(manifest.name, layer=manifest.layer)
        assert pack is not None, f"Knowledge pack {manifest.name!r} failed to load"
        for text in _strings(asdict(pack)):
            for line in text.splitlines():
                if _EXEMPT.search(line):
                    continue
                for match in _CONCEPT_REF.finditer(line):
                    if match.group(2) or "concept" in line.lower():
                        references.append(
                            PackConceptReference(
                                manifest.name,
                                int(match.group(1)),
                                match.group(2),
                            )
                        )
    return sorted(
        references,
        key=lambda reference: (
            reference.pack_name,
            reference.concept_id,
            reference.written_name or "",
        ),
    )


def is_seeded_fixture(graph_adapter: Any) -> bool:
    """True when the adapter's vocabulary database contains only the CI fixture."""
    with graph_adapter._integration_vocab_engine.connect() as connection:
        versions = connection.execute(
            sa.text("SELECT DISTINCT vocabulary_version FROM vocabulary")
        ).scalars().all()
    return bool(versions) and all(version == "fixture" for version in versions)


def _snomed_vocabulary_version(graph_adapter: Any) -> str:
    with graph_adapter._integration_vocab_engine.connect() as connection:
        versions = connection.execute(
            sa.text(
                "SELECT DISTINCT vocabulary_version FROM vocabulary "
                "WHERE vocabulary_id = 'SNOMED'"
            )
        ).scalars().all()
    unique_versions = sorted(set(versions))
    if len(unique_versions) != 1:
        raise ValueError(
            "Expected one SNOMED vocabulary_version; found "
            f"{unique_versions or 'no SNOMED vocabulary'}"
        )
    return str(unique_versions[0])


def snapshot_document(
    graph_adapter: Any,
    references: list[PackConceptReference] | None = None,
) -> dict[str, Any]:
    """Build the stable snapshot document from a configured vocabulary."""
    references = references if references is not None else pack_concept_references()
    return {
        "schema": SCHEMA,
        "vocabulary_version": _snomed_vocabulary_version(graph_adapter),
        "concepts": concept_entries_for_graph(graph_adapter, references),
    }


def concept_entries_for_graph(
    graph_adapter: Any, references: list[PackConceptReference]
) -> dict[str, dict[str, Any]]:
    """Return the snapshot fields for every distinct referenced concept ID."""
    concepts: dict[str, dict[str, Any]] = {}
    for concept_id in sorted({reference.concept_id for reference in references}):
        concept = graph_adapter.get_concept(concept_id)
        key = str(concept_id)
        if concept is None:
            concepts[key] = {"missing": True}
        else:
            concepts[key] = {
                "concept_name": concept["concept_name"],
                "vocabulary_id": concept["vocabulary_id"],
                "standard_concept": concept["standard_concept"],
                "invalid_reason": concept["invalid_reason"],
            }
    return concepts


def canonical_json(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_snapshots(
    expected: dict[str, Any], actual: dict[str, Any]
) -> list[str]:
    """Return readable field differences between a committed and live snapshot."""
    differences = []
    for field in ("schema", "vocabulary_version"):
        if expected.get(field) != actual.get(field):
            differences.append(
                f"{field}: snapshot={expected.get(field)!r}, live={actual.get(field)!r}"
            )
    expected_concepts = expected.get("concepts", {})
    actual_concepts = actual.get("concepts", {})
    for concept_id in sorted(expected_concepts.keys() | actual_concepts.keys()):
        before = expected_concepts.get(concept_id)
        after = actual_concepts.get(concept_id)
        if before is None:
            differences.append(f"concepts.{concept_id}: missing from snapshot; live={after!r}")
        elif after is None:
            differences.append(f"concepts.{concept_id}: snapshot={before!r}, missing live")
        elif before != after:
            differences.append(
                f"concepts.{concept_id}: snapshot={before!r}, live={after!r}"
            )
    return differences


def validate_pack_concept_snapshot(
    references: list[PackConceptReference], snapshot: dict[str, Any]
) -> list[str]:
    """Validate pack references against a committed snapshot without a database."""
    concepts = snapshot.get("concepts", {})
    referenced_ids = {str(reference.concept_id) for reference in references}
    errors: list[str] = []
    for reference in references:
        key = str(reference.concept_id)
        entry = concepts.get(key)
        if entry is None:
            errors.append(
                f"{reference.pack_name}: concept {key} is absent from the snapshot. "
                f"Run {REGENERATE_COMMAND}."
            )
            continue
        if (
            entry.get("missing")
            or entry.get("standard_concept") is not True
            or entry.get("invalid_reason") is not None
        ):
            errors.append(
                f"{reference.pack_name}: concept {key} is not standard and valid; "
                f"snapshot entry={json.dumps(entry, sort_keys=True)}"
            )
        written_name = reference.written_name
        concept_name = entry.get("concept_name")
        if written_name and concept_name and (
            written_name.lower() not in concept_name.lower()
            and concept_name.lower() not in written_name.lower()
        ):
            errors.append(
                f"{reference.pack_name}: concept {key} name mismatch: "
                f"{written_name!r} vs {concept_name!r}"
            )
    for concept_id in sorted(concepts.keys() - referenced_ids, key=int):
        errors.append(
            f"Snapshot contains unreferenced concept ID {concept_id}. "
            f"Run {REGENERATE_COMMAND}."
        )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Refresh the committed snapshot.")
    mode.add_argument("--check", action="store_true", help="Compare the live vocabulary.")
    args = parser.parse_args(argv)

    try:
        graph_adapter = load_graph_adapter()
        if is_seeded_fixture(graph_adapter):
            raise RuntimeError(
                "Refusing to use the seeded fixture vocabulary; configure a released "
                "OMOP vocabulary."
            )
        live = snapshot_document(graph_adapter)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.write:
        SNAPSHOT_PATH.write_text(canonical_json(live), encoding="utf-8")
        print(f"wrote {SNAPSHOT_PATH.relative_to(REPO_ROOT)}")
        return 0

    differences = compare_snapshots(load_snapshot(), live)
    for difference in differences:
        print(difference)
    if differences:
        print(f"Pack concept snapshot differs. If intended: {REGENERATE_COMMAND}")
        return 1
    print(
        f"Pack concept snapshot matches vocabulary {live['vocabulary_version']} "
        f"({len(live['concepts'])} concepts)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
