from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from typing import Literal, cast, get_args
from uuid import uuid4

ErrorCode = Literal[
    "NOT_FOUND",
    "INVALID_INPUT",
    "CONFLICT",
    "FORBIDDEN",
    "POLICY_DENIED",
    "BACKEND_UNAVAIL",
    "QUERY_ERROR",
    "QUERY_TIMEOUT",
    "FORMAT_BINARY_DECODE",
    "FORMAT_UNRECOGNISED",
    "MISSING_DEPENDENCY",
    "LEGACY_REGISTRY",
    "MISPLACED_REGISTRY",
    "MISSING_STORAGE_TABLE",
    "MODEL_REGISTRATION_CONFLICT",
    "READ_ONLY_STORE",
    "INTERNAL_ERROR",
]

ERROR_CODES = frozenset(get_args(ErrorCode))
RETRYABLE_ERROR_CODES = frozenset({"QUERY_TIMEOUT", "BACKEND_UNAVAIL"})


def is_retryable(code: str) -> bool:
    """Return whether retrying the same request may succeed later."""
    return code in RETRYABLE_ERROR_CODES


_URL_CREDENTIALS = re.compile(
    r"(?P<scheme>[a-z][a-z0-9+.-]*://)(?P<user>[^\s:/@]+):[^\s/@]+@",
    re.IGNORECASE,
)
_NAMED_SECRET = re.compile(
    r"(?i)\b(password|passwd|api[_-]?key|token|secret|credential)\s*([=:])\s*([^\s,;]+)"
)
_BEARER = re.compile(r"(?i)\bbearer\s+[^\s,;]+")


def scrub_error_message(message: str) -> str:
    """Remove common credential forms from an operator-facing error message."""

    safe = _URL_CREDENTIALS.sub(
        lambda match: f"{match.group('scheme')}{match.group('user')}:***@",
        str(message),
    )
    safe = _NAMED_SECRET.sub(
        lambda match: f"{match.group(1)}{match.group(2)}***",
        safe,
    )
    safe = _BEARER.sub("Bearer ***", safe)
    return safe[:2000]


def short_log_text(value: str, *, limit: int = 120) -> str:
    """Collapse whitespace and bound free text before logging it."""
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def internal_error_response(
    exc: BaseException,
    *,
    logger: logging.Logger,
    boundary: str,
) -> dict[str, str | bool]:
    """Log an unexpected defect and return a stable, correlation-safe result."""

    incident_id = uuid4().hex
    logger.exception(
        "Unexpected Groundworkers failure at %s (incident_id=%s)",
        boundary,
        incident_id,
        exc_info=exc,
    )
    return {
        "error": True,
        "code": "INTERNAL_ERROR",
        "message": f"An internal error occurred. Incident ID: {incident_id}.",
        "retryable": False,
    }


class GroundworkersError(Exception):
    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        target: str | None = None,
        hint: str | None = None,
    ):
        if code not in ERROR_CODES:
            raise ValueError(f"Unknown Groundworkers error code: {code}")
        self.code = cast(ErrorCode, code)
        self.message = scrub_error_message(message)
        self.target = target
        self.hint = scrub_error_message(hint) if hint is not None else None
        super().__init__(self.message)

    def to_dict(self) -> dict[str, str | bool]:
        # Thin tool functions can serialize this before reaching the MCP guard.
        if self.code != "QUERY_TIMEOUT" and is_query_canceled(self):
            return query_timeout_error().to_dict()
        result: dict[str, str | bool] = {
            "error": True,
            "code": self.code,
            "message": self.message,
            "retryable": is_retryable(self.code),
        }
        if self.target is not None:
            result["target"] = self.target
        if self.hint is not None:
            result["hint"] = self.hint
        return result


def exception_chain(exc: BaseException) -> Iterator[object]:
    """Walk driver and Python exception links without revisiting an error."""
    pending: list[object] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("orig", "__cause__", "__context__"):
            nested = getattr(current, attr, None)
            if nested is not None:
                pending.append(nested)


def is_query_canceled(exc: BaseException) -> bool:
    """Find the PostgreSQL query-cancel SQLSTATE in driver and wrapper errors."""
    return any(
        getattr(current, "sqlstate", None) == "57014"
        or getattr(current, "pgcode", None) == "57014"
        for current in exception_chain(exc)
    )


def query_timeout_error() -> GroundworkersError:
    return GroundworkersError(
        "QUERY_TIMEOUT",
        "The database query timed out. Narrow the request and try again.",
    )


def embedding_store_error(exc: BaseException) -> GroundworkersError | None:
    """Translate known omop-emb 3.0 store failures into public tool errors."""

    try:
        from omop_emb.model_registry.model_registry_orm import MIGRATION_COMMAND
        from omop_emb.utils.errors import (
            LegacyRegistryError,
            MisplacedRegistryError,
            MissingStorageTableError,
            ModelRegistrationConflictError,
            ReadOnlyStoreError,
        )
    except ImportError:
        return None

    if isinstance(exc, LegacyRegistryError):
        message = str(exc).lower()
        if "recognis" in message or "recogniz" in message or "partial" in message:
            return GroundworkersError("LEGACY_REGISTRY", str(exc))
        return GroundworkersError(
            "LEGACY_REGISTRY",
            "This embedding store predates omop-emb 3.0. The migration script is "
            "tracked in oa-configurator issue #40; once it ships, run: "
            f"{MIGRATION_COMMAND}",
        )
    if isinstance(exc, MisplacedRegistryError):
        return GroundworkersError(
            "MISPLACED_REGISTRY",
            "The omop-emb registry is outside the schema resolved for the 'registry' "
            "tag. Correct the vector-store schema configuration or move the registry "
            "to the resolved schema.",
        )
    if isinstance(exc, MissingStorageTableError):
        return GroundworkersError(
            "MISSING_STORAGE_TABLE",
            "The embedding registry refers to a model whose storage table is missing.",
        )
    if isinstance(exc, ModelRegistrationConflictError):
        field = getattr(exc, "conflict_field", "model metadata")
        return GroundworkersError(
            "MODEL_REGISTRATION_CONFLICT",
            f"The model registration conflicts on {field}. Only one store per model "
            "per database is supported; reuse the existing store or choose another database.",
        )
    if isinstance(exc, ReadOnlyStoreError):
        return GroundworkersError(
            "READ_ONLY_STORE",
            "This embedding store is read-only; write operations are refused.",
        )
    return None


__all__ = [
    "ERROR_CODES",
    "ErrorCode",
    "GroundworkersError",
    "embedding_store_error",
    "internal_error_response",
    "is_retryable",
    "scrub_error_message",
]
