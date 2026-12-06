from pydantic_core import to_json

from groundworkers.base.results import (
    TOOL_RESPONSE_BUDGET_BYTES,
    trim_response_list,
    trim_response_lists,
)


def test_response_within_budget_is_unchanged():
    response = {"items": ["café"], "status": "complete"}

    result, trimmed = trim_response_list(response, "items")

    assert result is response
    assert trimmed is False


def test_oversized_response_keeps_the_longest_prefix_that_fits():
    rows = [f"{index}: {'é' * 9_000}" for index in range(5)]
    response = {"items": rows, "status": "complete"}

    result, trimmed = trim_response_list(response, "items")

    assert trimmed is True
    assert result == {**response, "items": rows[:3]}
    assert len(to_json(result, fallback=str, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES
    assert (
        len(to_json({**response, "items": rows[:4]}, fallback=str, indent=2))
        > TOOL_RESPONSE_BUDGET_BYTES
    )
    assert response["items"] == rows


def test_response_can_trim_to_zero_items():
    response = {"items": ["a" * TOOL_RESPONSE_BUDGET_BYTES], "status": "complete"}

    result, trimmed = trim_response_list(response, "items")

    assert trimmed is True
    assert result == {**response, "items": []}


def test_oversized_metadata_returns_a_bounded_empty_error():
    response = {"items": [1], "metadata": "a" * TOOL_RESPONSE_BUDGET_BYTES}

    result, trimmed = trim_response_list(response, "items")

    assert trimmed is True
    assert result["items"] == []
    assert result["error"] is True
    assert len(to_json(result, fallback=str, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES


def test_later_lists_are_trimmed_only_after_earlier_lists_are_empty():
    rows = [f"{index}: {'é' * 9_000}" for index in range(3)]
    response = {"first": rows, "second": rows[:2], "status": "complete"}

    result, trimmed = trim_response_lists(response, ("first", "second"))

    assert trimmed is True
    assert result["first"] == rows[:1]
    assert result["second"] == rows[:2]
    assert len(to_json(result, fallback=str, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES


def test_empty_earlier_list_moves_trimming_to_the_next_list():
    rows = [f"{index}: {'é' * 9_000}" for index in range(5)]
    response = {"first": [], "second": rows}

    result, trimmed = trim_response_lists(response, ("first", "second"))

    assert trimmed is True
    assert result == {"first": [], "second": rows[:3]}
