"""Read and validate structured assets from a knowledge pack."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import ConfigDict, TypeAdapter

from groundworkers.services.knowledge.models import (
    CodeMap,
    NonBlank,
    NullCode,
    PackManifest,
    PackSlots,
    ShapePreset,
)

logger = logging.getLogger(__name__)
_NULL_CODE_LISTS = TypeAdapter(
    dict[NonBlank, list[NullCode]], config=ConfigDict(strict=True)
)


class PackSlotError(ValueError):
    """A declared asset could not be served from the effective pack."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Read YAML mappings without accepting repeated keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise ValueError(f"Duplicate YAML key {key!r} at {key_node.start_mark}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _read_null_codes(path: Path) -> dict[str, list[NullCode]]:
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    lists = _NULL_CODE_LISTS.validate_python(raw)
    for name, entries in lists.items():
        if len({item.code for item in entries}) != len(entries):
            raise ValueError(f"Duplicate null code in list {name!r}")
    return lists


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"Duplicate JSON key {key!r}")
        output[key] = value
    return output


def _read_code_map(path: Path) -> CodeMap:
    entries = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object
    )
    if not isinstance(entries, dict) or any(
        type(value) is not int and (type(value) is not float or not isfinite(value))
        for value in entries.values()
    ):
        raise ValueError(
            "Expected a JSON object mapping source codes to finite numbers"
        )
    canonical = json.dumps(
        entries, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return CodeMap(entries, sha256(canonical.encode("utf-8")).hexdigest())


def _read_shape_catalogue(path: Path) -> Path:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or set(raw) != {"shapes"}
        or not isinstance(raw["shapes"], list)
        or not all(isinstance(shape, dict) for shape in raw["shapes"])
    ):
        raise ValueError(
            "Expected a site catalogue containing a shapes list of mappings"
        )
    return path


def _load_asset[T](
    manifest: PackManifest,
    directory: Path,
    slot: str,
    filename: str,
    read: Callable[[Path], T],
) -> T:
    try:
        relative = Path(filename)
        path = (directory / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(directory):
            raise ValueError(
                "Asset path must be relative and stay inside its pack directory"
            )
        if not path.is_file():
            raise ValueError("Asset must be a readable regular file")
        return read(path)
    except (OSError, RuntimeError, ValueError, TypeError, yaml.YAMLError) as exc:
        pack = f"{manifest.layer}/{manifest.name}"
        logger.warning(
            "Invalid %s asset for knowledge pack %s at %s: %s",
            slot,
            pack,
            directory / filename,
            exc,
        )
        raise PackSlotError(
            f"Knowledge pack {pack!r} could not load slot {slot!r}."
        ) from exc


def load_pack_slots(manifest: PackManifest, pack_path: Path) -> PackSlots:
    files = manifest.slot_files
    return PackSlots(
        null_codes=(
            _load_asset(
                manifest, pack_path, "null_codes", files.null_codes, _read_null_codes
            )
            if files.null_codes is not None
            else {}
        ),
        code_maps={
            name: _load_asset(manifest, pack_path, "code_maps", file, _read_code_map)
            for name, file in files.code_maps.items()
        },
        shape_presets=tuple(
            ShapePreset(
                file,
                _load_asset(
                    manifest, pack_path, "shape_presets", file, _read_shape_catalogue
                ),
            )
            for file in files.shape_presets
        ),
    )
