"""Validated request bounds shared by tool schemas and services."""

from collections.abc import Callable
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from groundworkers.base.ancestry import (
    validate_ancestor_depth,
    validate_ancestor_limit,
)

DescendantLimit = Annotated[int, Field(strict=True, ge=1, le=10)]
NeighborLimit = Annotated[int, Field(strict=True, ge=1, le=100)]
EmbeddingNeighborLimit = Annotated[int, Field(strict=True, ge=1, le=20)]
ResultLimit = Annotated[int, Field(ge=1, le=50)]


def validate_descendant_limit(value: int) -> int:
    return TypeAdapter(DescendantLimit).validate_python(value)


def validate_neighbor_limit(value: int) -> int:
    return TypeAdapter(NeighborLimit).validate_python(value)


def validate_embedding_neighbor_limit(value: int) -> int:
    return TypeAdapter(EmbeddingNeighborLimit).validate_python(value)


def validate_mapping_context_limits(
    ancestor_limit: int,
    ancestor_max_depth: int,
    descendant_limit: int,
    neighbor_limit: int,
    embedding_neighbor_limit: int,
) -> tuple[int, int, int, int, int]:
    """Validate each mapping-context bound and name the invalid argument."""
    return (
        _validate_named("ancestor_limit", validate_ancestor_limit, ancestor_limit),
        _validate_named(
            "ancestor_max_depth", validate_ancestor_depth, ancestor_max_depth
        ),
        _validate_named("descendant_limit", validate_descendant_limit, descendant_limit),
        _validate_named("neighbor_limit", validate_neighbor_limit, neighbor_limit),
        _validate_named(
            "embedding_neighbor_limit",
            validate_embedding_neighbor_limit,
            embedding_neighbor_limit,
        ),
    )


def _validate_named(name: str, validator: Callable[[int], int], value: int) -> int:
    try:
        return validator(value)
    except ValidationError as exc:
        reasons = "; ".join(error["msg"] for error in exc.errors())
        raise ValueError(f"{name}: {reasons}") from exc
