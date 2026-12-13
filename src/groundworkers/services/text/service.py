from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ValidationError

from groundworkers.adapters.llm import LLMAdapter
from groundworkers.base.errors import GroundworkersError
from groundworkers.services.text.models import (
    DecomposeResult,
    DisambiguateResult,
    MappingCleanupResult,
    NormalizeResult,
)
from groundworkers.services.text.prompts import (
    TextPrompt,
    decompose_prompt,
    disambiguate_prompt,
    mapping_cleanup_prompt,
    normalize_prompt,
)


def _require_text(text: str) -> str:
    if not text.strip():
        raise ValueError("text must be a non-empty string")
    return text


class TextService:
    """Direct Python API for LLM-backed clinical text preprocessing.

    TextService interprets caller-provided clinical phrases. It normalizes
    single terms, decomposes multi-concept free text, and surfaces ranked
    interpretations when the input is ambiguous. The outputs are typed and
    ready to feed into downstream concept grounding workflows.

    All methods raise ValueError for invalid input and GroundworkersError for
    LLM backend failures or malformed structured responses.
    """

    def __init__(self, llm_adapter: LLMAdapter) -> None:
        self._llm = llm_adapter

    def normalize(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        model_name: str | None = None,
    ) -> NormalizeResult:
        """Normalize a clinical term, abbreviation, lay phrase, or misspelling."""
        prompt = normalize_prompt(_require_text(text), domain_hint=domain_hint)
        return self._call(prompt, NormalizeResult, model_name)

    async def async_normalize(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        model_name: str | None = None,
    ) -> NormalizeResult:
        prompt = normalize_prompt(_require_text(text), domain_hint=domain_hint)
        return await self._async_call(prompt, NormalizeResult, model_name)

    def mapping_cleanup(
        self,
        text: str,
        *,
        context: Mapping[str, object] | None = None,
        domain_hint: str | None = None,
        model_name: str | None = None,
    ) -> MappingCleanupResult:
        """Rewrite source text into a more mappable OMOP search phrase."""
        prompt = mapping_cleanup_prompt(
            _require_text(text), domain_hint=domain_hint, context=context
        )
        return self._call(prompt, MappingCleanupResult, model_name)

    async def async_mapping_cleanup(
        self,
        text: str,
        *,
        context: Mapping[str, object] | None = None,
        domain_hint: str | None = None,
        model_name: str | None = None,
    ) -> MappingCleanupResult:
        prompt = mapping_cleanup_prompt(
            _require_text(text), domain_hint=domain_hint, context=context
        )
        return await self._async_call(prompt, MappingCleanupResult, model_name)

    def decompose(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        max_terms: int = 10,
        model_name: str | None = None,
    ) -> DecomposeResult:
        """Decompose a free-text clinical description into normalized search terms."""
        prompt = decompose_prompt(
            _require_text(text), domain_hint=domain_hint, max_terms=max_terms
        )
        return self._call(prompt, DecomposeResult, model_name)

    async def async_decompose(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        max_terms: int = 10,
        model_name: str | None = None,
    ) -> DecomposeResult:
        prompt = decompose_prompt(
            _require_text(text), domain_hint=domain_hint, max_terms=max_terms
        )
        return await self._async_call(prompt, DecomposeResult, model_name)

    def disambiguate(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        max_interpretations: int = 5,
        model_name: str | None = None,
    ) -> DisambiguateResult:
        """List all plausible clinical interpretations of an ambiguous term."""
        prompt = disambiguate_prompt(
            _require_text(text),
            domain_hint=domain_hint,
            max_interpretations=max_interpretations,
        )
        return self._call(prompt, DisambiguateResult, model_name)

    async def async_disambiguate(
        self,
        text: str,
        *,
        domain_hint: str | None = None,
        max_interpretations: int = 5,
        model_name: str | None = None,
    ) -> DisambiguateResult:
        prompt = disambiguate_prompt(
            _require_text(text),
            domain_hint=domain_hint,
            max_interpretations=max_interpretations,
        )
        return await self._async_call(prompt, DisambiguateResult, model_name)

    def _call[T: BaseModel](
        self, prompt: TextPrompt, model_cls: type[T], model_name: str | None
    ) -> T:
        raw = self._llm.complete_structured(
            prompt.user,
            model_cls.model_json_schema(),
            system_prompt=prompt.system,
            model_name=model_name,
        )
        return _validate(raw, model_cls)

    async def _async_call[T: BaseModel](
        self, prompt: TextPrompt, model_cls: type[T], model_name: str | None
    ) -> T:
        raw = await self._llm.async_complete_structured(
            prompt.user,
            model_cls.model_json_schema(),
            system_prompt=prompt.system,
            model_name=model_name,
        )
        return _validate(raw, model_cls)


def _validate[T: BaseModel](raw: object, model_cls: type[T]) -> T:
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        raise GroundworkersError(
            "QUERY_ERROR",
            "LLM response did not match the expected structure.",
        ) from exc
