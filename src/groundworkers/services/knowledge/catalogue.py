"""Knowledge catalogue — discovers and filters pack manifests.

The catalogue reads from a packs/ directory tree structured as:
    packs/
        {layer}/
            {pack-name}/
                manifest.yaml
                rules.yaml        (optional)
                guidance.md       (optional)
                examples.yaml     (optional)

The catalogue is the single entry point for any agent or pipeline stage
that needs to discover which knowledge packs apply to a given job context.
It can be called at any phase — not only at source planning time.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import yaml

from groundworkers.base.lazy import LazyValue
from groundworkers.services.knowledge.models import (
    KNOWLEDGE_LAYERS,
    KnowledgeLayer,
    PackApplicability,
    PackContent,
    PackManifest,
    PackOrigin,
    PackSlotFiles,
)
from groundworkers.services.knowledge.slots import UniqueKeyLoader, load_pack_slots

logger = logging.getLogger(__name__)

_PACKS_ROOT = Path(__file__).resolve().parents[2] / "knowledge" / "packs"
type _PackKey = tuple[str, str]
type _RootEntry = tuple[Path, PackManifest | None]


class KnowledgeCatalogue:
    """Discovers pack manifests under a packs root directory and filters by context."""

    def __init__(
        self, packs_root: Path | Iterable[Path], *, bundled_root: Path | None = None
    ) -> None:
        if isinstance(packs_root, Path):
            packs_root = (packs_root,)
        bundled = bundled_root.resolve() if bundled_root is not None else None
        configured = dict.fromkeys(path.resolve() for path in packs_root)
        self._roots: list[tuple[Path, int | None]] = []
        if bundled is not None:
            self._roots.append((bundled, None))
            configured.pop(bundled, None)
        self._roots.extend((root, index) for index, root in enumerate(configured))
        self._cache = LazyValue(self._read_manifests)

    @classmethod
    def with_bundled(cls, configured_roots: Iterable[Path] = ()) -> KnowledgeCatalogue:
        """Load installed baseline packs, then the configured roots in order."""
        return cls(configured_roots, bundled_root=_PACKS_ROOT)

    def has_available_root(self) -> bool:
        return any(path.is_dir() for path, _ in self._roots)

    def query(
        self,
        *,
        source_system: str | None = None,
        domains: list[str] | None = None,
        section_names: list[str] | None = None,
        layer: KnowledgeLayer | None = None,
        include_local: bool = True,
        instrument: str | None = None,
    ) -> list[PackManifest]:
        """Return manifests whose applicability conditions match the given context."""
        manifests = self._load()
        results = []
        for manifest in manifests:
            if layer is not None and manifest.layer != layer:
                continue
            if not include_local and manifest.layer == "localisation":
                continue
            if manifest.applicability.matches(
                source_system=source_system,
                section_names=section_names,
                domains=domains,
                instrument=instrument,
            ):
                results.append(manifest)
        return results

    def all(self) -> list[PackManifest]:
        """Return all discovered manifests without filtering."""
        return list(self._load())

    def get_pack(
        self, name: str, *, layer: KnowledgeLayer | None = None
    ) -> PackContent | None:
        """Return one pack's manifest plus the content of its bundled files.

        Returns ``None`` when there is no match. A name shared by several layers
        requires an explicit layer. Missing guidance, rules or examples yield
        ``None`` for that field. A declared slot that cannot be loaded raises
        ``PackSlotError``.
        """
        matches = [
            manifest
            for manifest in self._load()
            if manifest.name == name and (layer is None or manifest.layer == layer)
        ]
        if len(matches) > 1:
            layers = ", ".join(manifest.layer for manifest in matches)
            raise ValueError(
                f"Knowledge pack {name!r} is ambiguous. Specify a layer: {layers}."
            )
        return _load_pack_content(deepcopy(matches[0])) if matches else None

    def invalidate(self) -> None:
        """Clear the manifest cache, forcing a re-read on next query."""
        self._cache.clear()

    def _load(self) -> list[PackManifest]:
        return self._cache.get()

    def _read_manifests(self) -> list[PackManifest]:
        manifests_by_key: dict[_PackKey, PackManifest] = {}
        for root, root_index in self._roots:
            _merge_root(root, root_index, manifests_by_key)
        return sorted(
            manifests_by_key.values(),
            key=lambda manifest: (manifest.layer, manifest.name),
        )


class KnowledgePackReader:
    """Read selected packs using the host's effective catalogue."""

    def __init__(self, catalogue: KnowledgeCatalogue) -> None:
        self._catalogue = catalogue

    def get_pack(
        self, name: str, *, layer: KnowledgeLayer | None = None
    ) -> PackContent | None:
        return self._catalogue.get_pack(name, layer=layer)


def _root_entries(
    root: Path, root_index: int | None
) -> Iterable[tuple[_PackKey, Path, PackManifest | None]]:
    for manifest_file in sorted(root.glob("*/*/manifest.yaml")):
        pack_dir = manifest_file.parent
        directory_layer = pack_dir.parent.name
        if directory_layer not in KNOWLEDGE_LAYERS:
            continue
        key = (directory_layer, pack_dir.name)
        origin = PackOrigin(
            kind="bundled" if root_index is None else "configured",
            root_index=root_index,
            relative_path=pack_dir.relative_to(root).as_posix(),
        )
        try:
            text = manifest_file.read_text(encoding="utf-8")
            raw = yaml.safe_load(text)
            layer, name = _manifest_identity(raw)
            key = (layer or directory_layer, name or pack_dir.name)
            if layer is None or name is None:
                raise ValueError(
                    "pack manifest requires a known layer and a nonblank name"
                )
            if "slots" in raw:
                raw = yaml.load(text, Loader=UniqueKeyLoader)
            manifest = _parse_manifest(raw, (layer, name), pack_dir, origin)
        except Exception as exc:
            logger.warning(
                "Skipping malformed knowledge pack %s: %s", manifest_file, exc
            )
            manifest = None
        yield key, manifest_file, manifest


def _merge_root(
    root: Path,
    root_index: int | None,
    effective: dict[_PackKey, PackManifest],
) -> None:
    entries: dict[_PackKey, _RootEntry] = {}
    try:
        for key, path, manifest in _root_entries(root, root_index):
            if (previous := entries.get(key)) is not None:
                logger.warning(
                    "Duplicate knowledge pack %s/%s at %s and %s. Blocking the key.",
                    *key,
                    previous[0],
                    path,
                )
                manifest = None
            entries[key] = (path, manifest)
    except OSError as exc:
        logger.warning("Could not scan knowledge packs root %s: %s", root, exc)
    for key, (path, manifest) in entries.items():
        if manifest is not None:
            effective[key] = manifest
        elif (earlier := effective.pop(key, None)) is not None:
            logger.warning(
                "Invalid override for knowledge pack %s/%s at %s. "
                "Removing earlier definition at %s/manifest.yaml.",
                *key,
                path,
                earlier.pack_path,
            )


def _manifest_identity(raw: Any) -> tuple[KnowledgeLayer | None, str | None]:
    if not isinstance(raw, dict):
        raise ValueError("pack manifest must be a YAML mapping")
    name, layer = raw.get("name"), raw.get("layer")
    return (
        cast(KnowledgeLayer, layer) if layer in KNOWLEDGE_LAYERS else None,
        name if isinstance(name, str) and name.strip() else None,
    )


def _parse_manifest(
    raw: dict[str, Any],
    identity: tuple[KnowledgeLayer, str],
    pack_dir: Path,
    origin: PackOrigin,
) -> PackManifest:
    layer, name = identity

    applicability_raw = raw.get("applicability", {})
    applicability = PackApplicability(
        always=applicability_raw.get("always", False),
        source_system=applicability_raw.get("source_system"),
        section_name_patterns=applicability_raw.get("section_name_patterns", []),
        domains=applicability_raw.get("domains", []),
        instrument=applicability_raw.get("instrument"),
    )

    return PackManifest(
        name=name,
        layer=layer,
        version=str(raw.get("version", "0.1")),
        shareability=raw.get("shareability", "public"),
        scope_summary=raw.get("scope_summary", ""),
        mechanisms=raw.get("mechanisms", []),
        applicability=applicability,
        see_also=raw.get("see_also", []),
        pack_path=pack_dir,
        origin=origin,
        slot_files=PackSlotFiles.model_validate(raw.get("slots", {})),
    )


def _read_text(pack_path: Path, filename: str) -> str | None:
    path = pack_path / filename
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None


def _read_yaml(pack_path: Path, filename: str) -> Any:
    text = _read_text(pack_path, filename)
    if text is None:
        return None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        logger.warning("Could not parse %s: %s", pack_path / filename, exc)
        return None


def _load_pack_content(manifest: PackManifest) -> PackContent:
    pack_path = manifest.pack_path
    if pack_path is None:
        return PackContent(manifest=manifest)
    return PackContent(
        manifest=manifest,
        guidance=_read_text(pack_path, "guidance.md"),
        rules=_read_yaml(pack_path, "rules.yaml"),
        examples=_read_yaml(pack_path, "examples.yaml"),
        slots=load_pack_slots(manifest, pack_path.resolve()),
    )
