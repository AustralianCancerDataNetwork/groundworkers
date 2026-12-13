"""LLM-backed clinical text semantics.

This package keeps the public TextService surface small and stable while
separating result models, prompt definitions, and service orchestration into
modules that can grow independently.
"""

from .models import (
    DecomposeResult,
    DecomposeTerm,
    DisambiguateResult,
    Interpretation,
    MappingCleanupResult,
    NormalizeResult,
)
from .prompts import (
    TextPrompt,
    decompose_prompt,
    disambiguate_prompt,
    mapping_cleanup_prompt,
    normalize_prompt,
)
from .service import TextService

__all__ = [
    "DecomposeResult",
    "DecomposeTerm",
    "DisambiguateResult",
    "Interpretation",
    "MappingCleanupResult",
    "NormalizeResult",
    "TextPrompt",
    "TextService",
    "decompose_prompt",
    "disambiguate_prompt",
    "mapping_cleanup_prompt",
    "normalize_prompt",
]
