"""Shared fields for tools that opt in to the structured reply contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from groundworkers.base.effects import PrincipalKind
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.results import trim_response_lists

ReplyStatus = Literal["ok", "ambiguous", "no_match", "partial"]


class Truncation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    truncated: Literal[True] = True
    reason: Literal["limit", "response_size"]
    returned: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    next_offset: int | None = Field(default=None, ge=0)


class ToolReply(BaseModel):
    """Base fields for a successful reply model; payload fields live beside these."""

    model_config = ConfigDict(extra="allow")
    item_fields: ClassVar[tuple[str, ...]] = ()

    status: ReplyStatus
    warnings: list[str] | None = None
    truncation: Truncation | None = None
    effective_params: dict[str, Any] | None = None


class AppendReceipt(BaseModel):
    record_id: str
    revision: int = Field(ge=1)
    supersedes: str | None
    duplicate: bool
    principal_kind: PrincipalKind


class AppendReply(ToolReply):
    receipt: AppendReceipt


@dataclass(frozen=True)
class LimitClamp:
    value: int
    effective_params: dict[str, int]


def clamp_limit(parameter: str, requested: int, maximum: int) -> LimitClamp:
    """Choose a bounded parameter value before running the query."""
    if not parameter:
        raise ValueError("parameter name must not be empty")
    if maximum < 1 or requested < 1:
        raise ValueError("requested value and maximum must be positive")
    value = min(requested, maximum)
    return LimitClamp(value, {parameter: value} if value != requested else {})


def describe_truncation(
    reason: Literal["limit", "response_size"],
    *,
    returned: int,
    total: int | None = None,
    next_offset: int | None = None,
) -> Truncation | None:
    """Describe a result cut after the query has established its page size."""
    if next_offset is None and (total is None or returned >= total):
        return None
    return Truncation(
        reason=reason,
        returned=returned,
        total=total,
        next_offset=next_offset,
    )


def response_size_truncation(
    trimmed_result: tuple[dict[str, Any], bool], *, list_key: str
) -> Truncation | None:
    """Convert the result of a response trimmer to reply-contract metadata."""
    response, was_trimmed = trimmed_result
    if not was_trimmed or response.get("error") is True:
        return None
    returned = response.get("returned", len(response.get(list_key) or []))
    return Truncation(
        reason="response_size",
        returned=returned,
        total=response.get("total"),
        next_offset=response.get("next_offset"),
    )


def batch_status(items: list[dict[str, Any]]) -> ReplyStatus:
    """Reply status of a batch, from the item outcomes it returns."""
    statuses = {item.get("status") for item in items}
    if "error" in statuses:
        return "partial"
    return "ok" if "ok" in statuses else "no_match"


def fit_batch_reply(reply: dict[str, Any], list_key: str) -> dict[str, Any]:
    """Fit a batch reply, then set its status from the items still returned.

    The trim keeps a prefix in input order; ``truncation`` reports the inputs cut.
    """
    fitted = dict(fit_search_reply(reply, list_key))
    fitted["status"] = batch_status(fitted[list_key])
    return fitted


def fit_search_reply(reply: dict[str, Any], *list_keys: str) -> dict[str, Any]:
    """Fit ranked lists within the tool budget and report how many items remain."""
    total = sum(len(reply.get(key, [])) for key in list_keys)

    def mark(candidate: dict[str, Any]) -> None:
        if "returned" in reply and "results" in list_keys:
            candidate["returned"] = len(candidate["results"])
        counts = {
            "returned": sum(len(candidate.get(key, [])) for key in list_keys),
            "total": total,
        }
        truncation = response_size_truncation((counts, True), list_key=list_keys[-1])
        assert truncation is not None
        candidate["truncation"] = truncation.model_dump()

    fitted, trimmed = trim_response_lists(reply, list_keys, update_trimmed=mark)
    if fitted.get("error") or (
        trimmed and total and not any(fitted.get(key) for key in list_keys)
    ):
        raise GroundworkersError(
            "QUERY_ERROR",
            "The search reply exceeds the response size budget.",
            hint="Use a narrower query or smaller limits.",
        )
    return fitted
