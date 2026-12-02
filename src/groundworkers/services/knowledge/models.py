"""Data models for knowledge pack manifests."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

KnowledgeLayer = Literal["core", "specialisation", "source", "localisation"]
KNOWLEDGE_LAYERS: tuple[KnowledgeLayer, ...] = (
    "core",
    "specialisation",
    "source",
    "localisation",
)
KnowledgeMechanism = Literal[
    "pre-compute", "context-inject", "post-filter", "convention-check"
]
Shareability = Literal["public", "shareable", "private"]
NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]


class ReasonReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    system: str
    code: NonBlank

    @field_validator("system")
    @classmethod
    def validate_uri(cls, uri: str) -> str:
        if not urlsplit(uri).scheme or any(char.isspace() for char in uri):
            raise ValueError("reason system must be an absolute terminology URI")
        if not uri.partition(":")[2]:
            raise ValueError("reason system URI is incomplete")
        return uri


class NullCode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    code: str
    meaning: NonBlank
    reason: ReasonReference


class PackSlotFiles(BaseModel):
    """Pack-relative files declared in the manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    null_codes: NonBlank | None = None
    code_maps: dict[NonBlank, NonBlank] = Field(default_factory=dict)
    shape_presets: list[NonBlank] = Field(default_factory=list)


@dataclass(frozen=True)
class CodeMap:
    entries: dict[str, int | float]
    sha256: str


@dataclass(frozen=True)
class ShapePreset:
    file: str
    path: Path


@dataclass(frozen=True)
class PackSlots:
    null_codes: dict[str, list[NullCode]] = field(default_factory=dict)
    code_maps: dict[str, CodeMap] = field(default_factory=dict)
    shape_presets: tuple[ShapePreset, ...] = ()


@dataclass(frozen=True)
class PackOrigin:
    kind: Literal["bundled", "configured"]
    relative_path: str
    root_index: int | None = None


@dataclass(frozen=True)
class PackApplicability:
    """Conditions for matching discovery queries and job context."""

    always: bool = False
    source_system: str | None = None
    section_name_patterns: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    instrument: str | None = None

    def __post_init__(self) -> None:
        if self.instrument is not None:
            if not isinstance(self.instrument, str) or not self.instrument.strip():
                raise ValueError("instrument must be a nonblank ID")
            if self.always:
                raise ValueError("instrument packs cannot specify always: true")
        # Reject bad regexes during discovery, before they can break a query.
        for pattern in self.section_name_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"invalid section_name_pattern {pattern!r}: {exc}"
                ) from exc

    def matches(
        self,
        *,
        source_system: str | None = None,
        section_names: list[str] | None = None,
        domains: list[str] | None = None,
        instrument: str | None = None,
    ) -> bool:
        if self.always:
            return True
        if self.instrument is not None:
            job_query = any(
                value is not None for value in (source_system, domains, section_names)
            )
            if (instrument is not None or job_query) and instrument != self.instrument:
                return False
        # The other filters ignore dimensions the caller left unspecified.
        if (
            self.source_system
            and source_system is not None
            and source_system != self.source_system
        ):
            return False
        if (
            self.domains
            and domains is not None
            and not any(d in domains for d in self.domains)
        ):
            return False
        if (
            self.section_name_patterns
            and section_names is not None
            and not any(
                re.search(pattern, name, re.IGNORECASE)
                for pattern in self.section_name_patterns
                for name in section_names
            )
        ):
            return False
        return True


@dataclass(frozen=True)
class PackManifest:
    """Parsed content of a pack's manifest.yaml."""

    name: str
    layer: KnowledgeLayer
    version: str
    shareability: Shareability
    scope_summary: str
    mechanisms: list[KnowledgeMechanism]
    applicability: PackApplicability
    see_also: list[str] = field(default_factory=list)
    pack_path: Path | None = None
    origin: PackOrigin | None = None
    slot_files: PackSlotFiles = field(default_factory=PackSlotFiles)

    def has_file(self, filename: str) -> bool:
        return self.pack_path is not None and (self.pack_path / filename).exists()


@dataclass(frozen=True)
class PackContent:
    """A pack's manifest plus the content of its bundled files.

    ``guidance`` is the raw markdown text of ``guidance.md`` (intended for
    context injection). ``rules`` and ``examples`` are the parsed YAML content
    of ``rules.yaml`` / ``examples.yaml`` (intended for programmatic use by the
    post-filter / convention-check mechanisms). Any field is ``None`` when the
    corresponding file is absent or could not be read.
    """

    manifest: PackManifest
    guidance: str | None = None
    rules: Any = None
    examples: Any = None
    slots: PackSlots = field(default_factory=PackSlots)
