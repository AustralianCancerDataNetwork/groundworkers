import pytest
from omop_graph.extensions.omop_alchemy import PredicateKind

from groundworkers.adapters.omop_graph import parse_predicate_kinds
from groundworkers.base.errors import GroundworkersError


def test_parse_predicate_kinds_is_case_insensitive():
    assert parse_predicate_kinds(["identity", "HIERARCHY"]) == frozenset(
        {PredicateKind.IDENTITY, PredicateKind.HIERARCHY}
    )


def test_parse_predicate_kinds_lists_installed_values_for_unknown_name():
    with pytest.raises(GroundworkersError, match="Valid values") as raised:
        parse_predicate_kinds(["identity", "nope"])

    assert raised.value.code == "INVALID_INPUT"
    assert all(kind.name in str(raised.value) for kind in PredicateKind)
