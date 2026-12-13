"""DomainService — LLM-assisted OMOP domain classification for data dictionary attributes.

Accepts a batch of field labels and their example response values, and returns a
mapping of label → domain string for any label that can be confidently
classified.  Labels that yield null or an unrecognised domain are omitted so that
callers fall through to the next resolution tier (keyword heuristics).

The classifications are hints for choosing a target CDM table.

This module publishes the classifier's output vocabulary; import it from here
rather than copying the values.

``CLASSIFIABLE_DOMAINS``
    The clinical outputs. Each is an OMOP ``domain_id`` that the ``domain-routing``
    knowledge pack routes to a CDM table.
``NON_CLINICAL``
    ``"Metadata"`` and ``"Identifier"``. These are *not* OMOP domains: they label
    fields that describe how data was collected or that only link records.
    Callers decide what to do with them; groundcrew, for example, skips such fields.
``DOMAIN_CLASSIFY_OUTPUTS``
    Both sets together: every value the classifier can return.
"""
from __future__ import annotations

from typing import Final

from groundworkers.adapters.llm import LLMAdapter

# Each output with the lines that describe it in the system prompt.
_CLINICAL_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "Measurement": (
        "quantitative observations or test results (lab values, vitals, scores, indices)",
    ),
    "Condition": ("diagnoses, diseases, disorders, symptoms, or clinical findings",),
    "Observation": (
        "qualitative assessments, social history, behavioural, or lifestyle factors",
    ),
    "Procedure": (
        "clinical interventions, surgeries, therapies, or diagnostic actions",
    ),
    "Drug": ("medications, substances, or pharmaceutical agents",),
    "Device": ("medical devices, equipment, or implants",),
}
_NON_CLINICAL_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "Metadata": (
        "administrative or operational data describing the data collection process",
        "rather than the subject's clinical state: form completion fields, examiner",
        "or staff initials or names, data entry timestamps, site or facility codes,",
        "form version numbers, quality flags, or any field that tracks how or by",
        "whom data was recorded",
    ),
    "Identifier": (
        "fields whose sole purpose is to uniquely label a record or entity:",
        "participant IDs, subject numbers, case numbers, medical record numbers,",
        "study enrolment IDs, or any opaque token used only for linkage",
    ),
}

CLASSIFIABLE_DOMAINS: Final[tuple[str, ...]] = tuple(_CLINICAL_DESCRIPTIONS)
NON_CLINICAL: Final[tuple[str, ...]] = tuple(_NON_CLINICAL_DESCRIPTIONS)
DOMAIN_CLASSIFY_OUTPUTS: Final[frozenset[str]] = frozenset(
    CLASSIFIABLE_DOMAINS + NON_CLINICAL
)


def _describe_outputs() -> str:
    lines: list[str] = []
    for name, (first, *rest) in (
        _CLINICAL_DESCRIPTIONS | _NON_CLINICAL_DESCRIPTIONS
    ).items():
        lines.append(f"  {name:<12} — {first}")
        lines.extend(f"{'':17}{line}" for line in rest)
    return "\n".join(lines)


_DOMAIN_SYSTEM = f"""\
You are a clinical data analyst assigning domains to data dictionary fields.
Given field labels and their possible response values, classify each label into the
most appropriate domain.
Respond with raw JSON only — no markdown fences, no prose.

Valid domains:
{_describe_outputs()}

Use null when a label cannot be confidently classified into a single domain.
"""

_DOMAIN_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "description": "Mapping from field label to domain string, or null when uncertain.",
    "additionalProperties": {
        "oneOf": [
            {
                "type": "string",
                "enum": sorted(DOMAIN_CLASSIFY_OUTPUTS),
            },
            {"type": "null"},
        ]
    },
}


class DomainService:
    """Classify data dictionary field labels into OMOP CDM domains via the LLM adapter."""

    def __init__(self, llm: LLMAdapter) -> None:
        self._llm = llm

    def classify_attributes(
        self,
        label_values: dict[str, list[str]],
        model_name: str | None = None,
    ) -> dict[str, str]:
        """Classify field labels into OMOP domains.

        *label_values* maps each field label text to a (possibly empty) list of
        example response-value strings.  Returns a dict containing only labels
        that received a valid domain string — labels mapped to null or an
        unrecognised value are excluded so callers fall through to the next tier.

        Raises ``BACKEND_UNAVAIL`` when the LLM cannot be reached.
        Raises ``QUERY_ERROR`` when the response is not valid JSON.
        """
        if not label_values:
            return {}

        prompt = _build_domain_prompt(label_values)

        raw = self._llm.complete_structured(
            prompt,
            _DOMAIN_RESPONSE_SCHEMA,
            system_prompt=_DOMAIN_SYSTEM,
            model_name=model_name,
        )

        return {
            label: domain
            for label, domain in raw.items()
            if isinstance(domain, str) and domain in DOMAIN_CLASSIFY_OUTPUTS
        }

    async def async_classify_attributes(
        self,
        label_values: dict[str, list[str]],
        model_name: str | None = None,
    ) -> dict[str, str]:
        """Async MCP-facing variant of :meth:`classify_attributes`."""

        if not label_values:
            return {}
        raw = await self._llm.async_complete_structured(
            _build_domain_prompt(label_values),
            _DOMAIN_RESPONSE_SCHEMA,
            system_prompt=_DOMAIN_SYSTEM,
            model_name=model_name,
        )
        return {
            label: domain
            for label, domain in raw.items()
            if isinstance(domain, str) and domain in DOMAIN_CLASSIFY_OUTPUTS
        }


def _build_domain_prompt(label_values: dict[str, list[str]]) -> str:
    lines: list[str] = ["Classify each field into the most appropriate OMOP CDM domain."]
    lines.append('Return a JSON object: {"<label>": "<domain or null>", ...}\n')
    for i, (label, values) in enumerate(label_values.items(), 1):
        lines.append(f'{i}. Label: "{label}"')
        if values:
            lines.append(f'   Values: {" | ".join(values[:10])}')
    return "\n".join(lines)
