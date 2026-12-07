"""Expose the knowledge pack catalogue and selected pack content over MCP."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Annotated, Any

from pydantic import Field

from groundworkers.base.errors import GroundworkersError
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.knowledge import (
    KnowledgeCatalogue,
    PackManifest,
    PackSlotError,
    PackSlots,
)
from groundworkers.services.knowledge.models import KNOWLEDGE_LAYERS, KnowledgeLayer
from groundworkers.toolsets import Toolset

logger = logging.getLogger(__name__)

_KNOWN_PACK_FILES = ("manifest.yaml", "rules.yaml", "guidance.md", "examples.yaml")


def _manifest_payload(manifest: PackManifest) -> dict[str, Any]:
    return {
        "name": manifest.name,
        "layer": manifest.layer,
        "version": manifest.version,
        "shareability": manifest.shareability,
        "scope_summary": manifest.scope_summary,
        "mechanisms": manifest.mechanisms,
        "applicability": asdict(manifest.applicability),
        "see_also": manifest.see_also,
        "files_present": [
            file for file in _KNOWN_PACK_FILES if manifest.has_file(file)
        ],
        "origin": asdict(manifest.origin) if manifest.origin is not None else None,
        "declared_slots": sorted(manifest.slot_files.model_fields_set),
    }


def _slots_payload(slots: PackSlots) -> dict[str, Any]:
    return {
        "null_codes": {
            name: [entry.model_dump(mode="json") for entry in entries]
            for name, entries in slots.null_codes.items()
        },
        "code_maps": {
            name: asdict(code_map) for name, code_map in slots.code_maps.items()
        },
        "shape_presets": [preset.file for preset in slots.shape_presets],
    }


def _parse_layer(layer: str | None) -> KnowledgeLayer | None:
    for known in KNOWLEDGE_LAYERS:
        if layer == known:
            return known
    if layer is not None:
        raise GroundworkersError(
            "INVALID_INPUT",
            "layer must be one of: core, specialisation, source, localisation",
        )
    return None


def register_knowledge_tools(
    server: GroundworkersMCPServer, catalogue: KnowledgeCatalogue
) -> bool:
    """Register the knowledge tools and resource when a packs root is available."""
    if not catalogue.has_available_root():
        logger.info("No knowledge packs roots found; knowledge tools not registered.")
        return False

    @server.resource(
        "knowledge://catalogue",
        description=(
            "Full index of knowledge packs, including their origin and declared slots. "
            "Use knowledge_catalogue to filter by job context."
        ),
    )
    def knowledge_catalogue_resource() -> str:
        return json.dumps(_catalogue_payload(catalogue.all()))

    @server.tool(
        "knowledge_catalogue",
        toolsets=(Toolset.KNOWLEDGE,),
        required_backends=(),
        cost_class="point",
        data_class="vocabulary-derived",
    )
    def knowledge_catalogue(
        source_system: Annotated[
            str | None,
            Field(description="Detected source system (from source_plan), if any."),
        ] = None,
        domains: Annotated[
            list[str] | None,
            Field(
                description='OMOP domains involved in the job, for example ["Measurement", "Drug"].'
            ),
        ] = None,
        section_names: Annotated[
            list[str] | None,
            Field(
                description="Section names from the source, used to detect a specialty."
            ),
        ] = None,
        layer: Annotated[
            str | None,
            Field(
                description="Restrict to core, specialisation, source or localisation."
            ),
        ] = None,
        include_local: Annotated[
            bool, Field(description="Include local site packs (default true).")
        ] = True,
        instrument: Annotated[
            str | None,
            Field(
                description="Exact versioned instrument ID from the job context, if known."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Find applicable knowledge packs and their declared slots.

        Call at the start of a mapping or review job, before choosing between
        candidates. Read selected packs with knowledge_pack.
        """
        return _catalogue_payload(
            catalogue.query(
                source_system=source_system,
                domains=domains,
                section_names=section_names,
                layer=_parse_layer(layer),
                include_local=include_local,
                instrument=instrument,
            )
        )

    @server.tool(
        "knowledge_pack",
        toolsets=(Toolset.KNOWLEDGE,),
        required_backends=(),
        cost_class="point",
        data_class="vocabulary-derived",
    )
    def knowledge_pack(
        name: Annotated[
            str,
            Field(
                description="Pack name from knowledge_catalogue, for example standard-concept-preference."
            ),
        ],
        layer: Annotated[
            str | None,
            Field(
                description="Layer from knowledge_catalogue when the pack name is shared."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Read a pack's guidance, rules, examples and structured convention slots.

        Use the pack name and layer from knowledge_catalogue to identify it.
        """
        try:
            content = catalogue.get_pack(name, layer=_parse_layer(layer))
        except PackSlotError as exc:
            raise GroundworkersError("BACKEND_UNAVAIL", str(exc)) from exc
        if content is None:
            raise GroundworkersError(
                "NOT_FOUND", f"Knowledge pack {name!r} was not found"
            )
        return {
            **_manifest_payload(content.manifest),
            "guidance": content.guidance,
            "rules": content.rules,
            "examples": content.examples,
            "slots": _slots_payload(content.slots),
        }

    return True


def _catalogue_payload(manifests: list[PackManifest]) -> dict[str, Any]:
    return {
        "packs": [_manifest_payload(manifest) for manifest in manifests],
        "total": len(manifests),
    }
