from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NotRequired, TypedDict

from pydantic import BaseModel, Field
from pydantic_core import to_json

TOOL_RESPONSE_BUDGET_BYTES = 65_536


def fits_tool_budget(response: dict[str, Any]) -> bool:
    return len(to_json(response, fallback=str, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES


def largest_fitting_response(
    build: Callable[[int], dict[str, Any]], upper: int
) -> dict[str, Any] | None:
    """Return ``build(count)`` for the largest count in ``0..upper`` that fits.

    Returns None when even ``build(0)`` exceeds the budget. The serialized size
    must grow monotonically with the count.
    """
    best = build(0)
    if not fits_tool_budget(best):
        return None
    left, right = 1, upper
    while left <= right:
        count = (left + right) // 2
        candidate = build(count)
        if fits_tool_budget(candidate):
            best = candidate
            left = count + 1
        else:
            right = count - 1
    return best


def trim_response_lists(
    response: dict[str, Any],
    list_keys: Sequence[str],
    *,
    update_trimmed: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Trim lists from their ends, in key order, until the response fits.

    A later list is cut only after every earlier list is empty. A trimmed
    response can update its metadata or dependent lists before measurement.
    """
    if fits_tool_budget(response):
        return response, False

    current = response
    for key in list_keys:
        items = current.get(key) or []
        if not items:
            continue

        def prefix(
            count: int,
            base: dict[str, Any] = current,
            key: str = key,
            items: list[Any] = items,
        ) -> dict[str, Any]:
            candidate = {**base, key: items[:count]}
            if update_trimmed is not None:
                update_trimmed(candidate)
            return candidate

        best = largest_fitting_response(prefix, len(items))
        if best is not None:
            return best, True
        current = {**current, key: []}

    error = {
        "error": True,
        "code": "QUERY_ERROR",
        "message": "Response metadata exceeds the size budget. Try a narrower request.",
    }
    empty = {**{key: [] for key in list_keys}, **error}
    return (empty if fits_tool_budget(empty) else error), True


def trim_response_list(
    response: dict[str, Any],
    list_key: str,
    *,
    order_for_trim: Callable[[list[Any]], list[Any]] | None = None,
    update_trimmed: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Keep the longest prefix of one list that fits FastMCP's text serialization.

    ``order_for_trim`` reorders the list only when the response must be cut.
    """
    if fits_tool_budget(response):
        return response, False
    if order_for_trim is not None:
        response = {**response, list_key: order_for_trim(response[list_key])}
    return trim_response_lists(response, (list_key,), update_trimmed=update_trimmed)


class DetailResult(BaseModel):
    resource_id: str
    item: dict[str, Any] | None


class ListResult(BaseModel):
    resource_id: str
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int
    limit: int
    offset: int


class SearchHit(BaseModel):
    id: str | int
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    resource_id: str
    query: str | None = None
    items: list[SearchHit] = Field(default_factory=list)
    limit: int = 10


class DatasetStatus(BaseModel):
    module: str
    enabled: bool
    resources: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class EmbeddingResultCount(TypedDict):
    requested: int
    returned: int
    dropped_not_in_vocabulary: NotRequired[int]


def embedding_result_count(
    requested: int,
    returned: int,
    warnings: list[str] | None,
    *,
    label: str = "Embedding search",
    dropped_not_in_vocabulary: int | None = None,
) -> EmbeddingResultCount:
    """Count a search's hits against the request.

    ``dropped_not_in_vocabulary`` counts embedding hits removed because the
    served CDM has no ``concept`` row for them; it is reported when given.
    """
    if returned < requested and warnings is not None:
        warnings.append(
            f"{label} returned {returned} of {requested} requested results."
        )
    count: EmbeddingResultCount = {"requested": requested, "returned": returned}
    if dropped_not_in_vocabulary is not None:
        count["dropped_not_in_vocabulary"] = dropped_not_in_vocabulary
    return count


def enum_value(value: object) -> str | None:
    """Render an enum (or a plain value) as the string a result payload carries.

    Backends hand back either an enum member or an already-plain value
    depending on version and code path, and MCP payloads must be JSON-safe
    either way. ``None`` passes through so an unset field stays unset rather
    than becoming the string ``"None"``.
    """
    if value is None:
        return None
    return str(getattr(value, "value", value))


def required_enum_value(value: object) -> str:
    """``enum_value`` for a source that cannot be null.

    Raises rather than returning ``None`` so a genuinely absent value fails
    loudly. The previous per-module copies stringified ``None`` into the literal
    text ``"None"``, which reached the operator as if it were a real value.
    """
    rendered = enum_value(value)
    if rendered is None:
        raise ValueError("Expected a value for a non-nullable enum field, got None.")
    return rendered
