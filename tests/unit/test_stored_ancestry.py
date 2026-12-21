"""Behavioral contract for stored ancestry reads."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omop_alchemy.cdm.model.vocabulary import (
    Concept,
    Concept_Ancestor,
    Concept_Class,
    Vocabulary,
)
from omop_alchemy.toolkit.core.concepts import ConceptSetItem
from sqlalchemy import create_engine

from groundworkers.adapters.omop_graph import OmopGraphAdapter
from groundworkers.base.errors import GroundworkersError
from groundworkers.services.graph import GraphService
from groundworkers.services.mapping import MappingService
from tests.support.omop import seed_relationship_classification


def _seed_concept_rows(engine):
    Concept.__table__.create(engine)
    with engine.begin() as conn:
        conn.execute(
            Concept.__table__.insert(),
            [
                {
                    "concept_id": concept_id,
                    "concept_name": str(concept_id),
                    "domain_id": "Drug",
                    "vocabulary_id": "RxNorm",
                    "concept_class_id": class_id,
                    "standard_concept": "S",
                    "concept_code": str(concept_id),
                    "valid_start_date": date(2000, 1, 1),
                    "valid_end_date": date(2099, 12, 31),
                }
                for concept_id, class_id in [
                    (1, "Clinical Drug"),
                    (2, "Branded Drug"),
                    (3, "Clinical Drug"),
                    (20, "Branded Drug"),
                    (30, "Clinical Drug"),
                ]
            ],
        )


@pytest.fixture
def adapter():
    engine = create_engine("sqlite:///:memory:").execution_options(
        schema_translate_map={"vocab": None, "primary": None, "results": None}
    )
    Concept_Ancestor.__table__.create(engine)
    Concept_Class.__table__.create(engine)
    Vocabulary.__table__.create(engine)
    seed_relationship_classification(engine, ["Is a"])
    _seed_concept_rows(engine)
    with engine.begin() as conn:
        conn.execute(
            Concept_Class.__table__.insert(),
            [
                {
                    "concept_class_id": name,
                    "concept_class_name": name,
                    "concept_class_concept_id": 1,
                }
                for name in ["Clinical Drug", "Branded Drug"]
            ],
        )
        conn.execute(
            Vocabulary.__table__.insert(),
            [
                {
                    "vocabulary_id": name,
                    "vocabulary_name": name,
                    "vocabulary_concept_id": 1,
                }
                for name in ["RxNorm", "SNOMED"]
            ],
        )
    rows = [
        (1, 1, 0),
        (1, 10, 0),
        (2, 10, 1),
        (1, 20, 1),
        (2, 20, 1),
        (1, 30, 2),
        (2, 30, 2),
        (3, 20, 3),
    ]
    with engine.begin() as conn:
        conn.execute(
            Concept_Ancestor.__table__.insert(),
            [
                {
                    "descendant_concept_id": child,
                    "ancestor_concept_id": parent,
                    "min_levels_of_separation": depth,
                    "max_levels_of_separation": depth + 1,
                }
                for child, parent, depth in rows
            ],
        )
    instance = OmopGraphAdapter(engine)
    yield instance
    engine.dispose()


def _mapping(adapter, monkeypatch, *, absent=(), inactive=()):
    def views(ids, *, strict=False):
        assert strict
        return {
            cid: {
                "concept_id": cid,
                "concept_name": str(cid),
                "domain_id": "Drug",
                "standard_concept": True,
                "is_active": cid not in inactive,
                "concept_class_id": "Branded Drug" if cid == 20 else "Clinical Drug",
                "vocabulary_id": "RxNorm",
            }
            for cid in ids
            if cid not in absent
        }

    monkeypatch.setattr(adapter, "concept_views", views)
    return MappingService(Mock(), graph_service=GraphService(adapter))


def test_query_keeps_distinct_zero_distance_and_excludes_self(adapter):
    rows = adapter.ancestor_rows([1, 1], max_separation=0)
    assert rows == [
        {
            "descendant_concept_id": 1,
            "ancestor_concept_id": 10,
            "min_levels_of_separation": 0,
            "max_levels_of_separation": 1,
        }
    ]
    assert adapter.ancestor_rows([]) == []


def test_ancestor_rows_include_the_stored_self_row_on_request(adapter):
    rows = adapter.ancestor_rows([1], max_separation=0, include_self=True)
    assert [row["ancestor_concept_id"] for row in rows] == [1, 10]


def test_has_ancestor_counts_only_a_stored_self_row(adapter):
    assert adapter.has_ancestor(1, 1)
    assert not adapter.has_ancestor(2, 2)
    assert adapter.has_ancestor(1, 10)
    assert not adapter.has_ancestor(10, 1)


def test_descendant_pages_compose_to_the_unpaged_stored_result(adapter, monkeypatch):
    views = {
        concept_id: {
            "concept_id": concept_id,
            "concept_name": str(concept_id),
            "domain_id": "Condition",
            "standard_concept": True,
        }
        for concept_id in (1, 2, 20)
    }
    monkeypatch.setattr(
        adapter, "get_concept", lambda concept_id: views.get(concept_id)
    )
    monkeypatch.setattr(
        adapter,
        "concept_views",
        lambda concept_ids, strict=False: {
            concept_id: views[concept_id]
            for concept_id in concept_ids
            if concept_id in views
        },
    )
    graph = GraphService(adapter)

    unpaged = graph.get_descendants(20, 2)
    first = graph.get_descendants(20, 2, limit=1, offset=0)
    second = graph.get_descendants(20, 2, limit=1, offset=1)

    first_ids = [row["concept_id"] for row in first["descendants"]]
    second_ids = [row["concept_id"] for row in second["descendants"]]
    assert first["total"] == second["total"] == len(unpaged) == 2
    assert first_ids == [1]
    assert second_ids == [2]
    assert set(first_ids).isdisjoint(second_ids)
    assert first_ids + second_ids == [row["concept_id"] for row in unpaged]


def test_descendant_class_filter_applies_before_paging_and_counts_filtered_rows(
    adapter, monkeypatch
):
    views = {
        concept_id: {
            "concept_id": concept_id,
            "concept_name": str(concept_id),
            "domain_id": "Drug",
            "standard_concept": True,
            "concept_class_id": class_id,
        }
        for concept_id, class_id in [
            (1, "Clinical Drug"),
            (3, "Clinical Drug"),
            (20, "Branded Drug"),
        ]
    }
    monkeypatch.setattr(
        adapter, "get_concept", lambda concept_id: views.get(concept_id)
    )
    monkeypatch.setattr(
        adapter,
        "concept_views",
        lambda concept_ids, strict=False: {
            concept_id: views[concept_id]
            for concept_id in concept_ids
            if concept_id in views
        },
    )
    graph = GraphService(adapter)

    first = graph.get_descendants(20, 3, limit=1, concept_class_ids=["Clinical Drug"])
    second = graph.get_descendants(
        20, 3, limit=1, offset=1, concept_class_ids=["Clinical Drug"]
    )

    assert first["total"] == second["total"] == 2
    assert [row["concept_id"] for row in first["descendants"]] == [1]
    assert [row["concept_id"] for row in second["descendants"]] == [3]
    assert {row["concept_id"] for row in first["descendants"]}.isdisjoint(
        row["concept_id"] for row in second["descendants"]
    )
    assert all(
        row["concept_class_id"] == "Clinical Drug"
        for page in (first, second)
        for row in page["descendants"]
    )


def test_descendant_class_filter_rejects_unknown_class(adapter):
    with pytest.raises(GroundworkersError) as exc_info:
        adapter.descendant_rows(20, 3, concept_class_ids=["Clinical Drugg"])

    assert exc_info.value.to_dict() == {
        "error": True,
        "code": "INVALID_INPUT",
        "message": "Invalid concept class constraint(s): ['Clinical Drugg']. "
        "Available: ['Branded Drug', 'Clinical Drug']",
        "retryable": False,
    }


def test_mapping_descendant_limit_pages_depth_three_rows(adapter, monkeypatch):
    mapping = _mapping(adapter, monkeypatch)
    monkeypatch.setattr(
        adapter,
        "get_concept",
        lambda concept_id: {
            "concept_id": concept_id,
            "vocabulary_id": "RxNorm",
            "concept_code": str(concept_id),
        },
    )

    result = mapping.concept_mapping_context(
        20,
        include_standard_mapping=False,
        include_ancestors=False,
        include_descendants=True,
        include_relationship_summary=False,
        include_neighbors=False,
        descendant_limit=2,
    )

    assert [row["concept_id"] for row in result["descendants"]] == [1, 2]
    assert [row["depth"] for row in result["descendants"]] == [1, 1]
    assert result["descendant_scope"] == {
        "max_depth": 3,
        "limit": 2,
        "total": 3,
        "truncated": True,
    }


def test_query_reports_unknown_concepts(adapter):
    with pytest.raises(GroundworkersError) as exc:
        adapter.ancestor_rows([999], max_separation=1)
    assert exc.value.code == "NOT_FOUND"


def test_shared_ancestor_preserves_zero_distances_and_cross_class_ties(
    adapter, monkeypatch
):
    mapping = _mapping(adapter, monkeypatch)
    generic = mapping.concept_shared_standard_ancestor([1, 2, 1])
    assert generic["selection_reason"] == "multiple_nearest_shared_ancestors"
    assert [(r["concept_id"], r["depth"]) for r in generic["common_ancestors"]] == [
        (10, 1),
        (20, 1),
        (30, 2),
    ]
    constrained = mapping.concept_shared_standard_ancestor(
        [1, 2], concept_class_ids=["Clinical Drug"], vocabulary_ids=["RxNorm"]
    )
    assert constrained["selected_ancestor"]["concept_id"] == 10
    assert constrained["selected_ancestor"]["depth"] == 1
    assert (
        mapping.concept_shared_standard_ancestor([1, 2], max_depth=0)["status"]
        == "no_match"
    )
    with pytest.raises(ValueError):
        mapping.concept_shared_standard_ancestor([1, 2], concept_class_ids=[])
    assert (
        mapping.concept_shared_standard_ancestor([1, 2], vocabulary_ids=["SNOMED"])[
            "status"
        ]
        == "no_match"
    )


def test_stored_maps_add_self_even_without_stored_self_row(adapter, monkeypatch):
    _mapping(adapter, monkeypatch)
    result = GraphService(adapter).get_stored_ancestor_maps([2], 0)
    assert result[2][2]["depth"] == 0


def test_inactive_ancestor_is_not_selected(adapter, monkeypatch):
    mapping = _mapping(adapter, monkeypatch, inactive=(10, 20))
    assert (
        mapping.concept_shared_standard_ancestor([1, 2])["selected_ancestor"][
            "concept_id"
        ]
        == 30
    )


@pytest.mark.parametrize("absent,code", [((2,), "NOT_FOUND"), ((10,), "QUERY_ERROR")])
def test_missing_concepts_fail_explicitly(adapter, monkeypatch, absent, code):
    mapping = _mapping(adapter, monkeypatch, absent=absent)
    with pytest.raises(GroundworkersError) as exc:
        mapping.concept_shared_standard_ancestor([1, 2])
    assert exc.value.code == code


def test_metadata_backend_failure_is_not_a_no_match(adapter, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(adapter, "_get_kg", lambda: SimpleNamespace(concept_views=fail))
    with pytest.raises(GroundworkersError):
        adapter.concept_views([1], strict=True)
    assert adapter.concept_views([1]) == {}


def test_ancestry_backend_failure_is_not_a_no_match(adapter, monkeypatch):
    def fail():
        raise RuntimeError("ancestry unavailable")

    monkeypatch.setattr(adapter, "_cdm_session_factory", fail)
    with pytest.raises(GroundworkersError):
        adapter.ancestor_rows([1])


def test_shared_ancestor_rejects_mixed_input_domains(adapter, monkeypatch):
    mapping = _mapping(adapter, monkeypatch)
    get_views = adapter.concept_views

    def mixed_views(ids, *, strict=False):
        result = get_views(ids, strict=strict)
        result[2]["domain_id"] = "Condition"
        return result

    monkeypatch.setattr(adapter, "concept_views", mixed_views)
    with pytest.raises(GroundworkersError) as error:
        mapping.concept_shared_standard_ancestor([1, 2])
    assert error.value.code == "INVALID_INPUT"
    assert error.value.target == "concept_ids"
    assert "1: Drug" in error.value.hint and "2: Condition" in error.value.hint


def test_shared_ancestor_can_select_an_input_itself_at_zero_distance(
    adapter, monkeypatch
):
    mapping = _mapping(adapter, monkeypatch)
    with adapter.engine.begin() as conn:
        conn.execute(
            Concept_Ancestor.__table__.insert(),
            {
                "descendant_concept_id": 2,
                "ancestor_concept_id": 1,
                "min_levels_of_separation": 0,
                "max_levels_of_separation": 0,
            },
        )
    result = mapping.concept_shared_standard_ancestor([1, 2], max_depth=0)
    assert result["selected_ancestor"]["concept_id"] == 1
    assert result["selected_ancestor"]["depth"] == 0


def test_concept_set_members_subtracts_exclusions_in_sql(adapter):
    members = adapter.concept_set_members(
        [
            ConceptSetItem(20, include_descendants=True),
            ConceptSetItem(2, is_excluded=True),
        ],
        domain_id=None,
        limit=10,
    )
    assert members.resolved_ids == [1, 3, 20]
    assert members.resolved_total == 3
    assert members.excluded_ids == [2]
    assert members.excluded_total == 1


def test_concept_set_members_keep_a_listed_concept_under_an_exclusion(adapter):
    members = adapter.concept_set_members(
        [
            ConceptSetItem(20, include_descendants=True),
            ConceptSetItem(2),
            ConceptSetItem(2, is_excluded=True),
        ],
        domain_id=None,
        limit=10,
    )
    assert members.resolved_ids == [1, 2, 3, 20]


def test_concept_set_members_keep_exact_totals_beyond_the_row_limit(adapter):
    members = adapter.concept_set_members(
        [ConceptSetItem(20, include_descendants=True)], domain_id=None, limit=2
    )
    assert members.resolved_ids == [1, 2]
    assert members.resolved_total == 4


def test_concept_set_members_report_concepts_outside_the_domain(adapter):
    with adapter.engine.begin() as conn:
        conn.execute(
            Concept.__table__.insert(),
            {
                "concept_id": 40,
                "concept_name": "Lab test",
                "domain_id": "Measurement",
                "vocabulary_id": "RxNorm",
                "concept_class_id": "Clinical Drug",
                "standard_concept": "S",
                "concept_code": "40",
                "valid_start_date": date(2000, 1, 1),
                "valid_end_date": date(2099, 12, 31),
            },
        )
        conn.execute(
            Concept_Ancestor.__table__.insert(),
            {
                "descendant_concept_id": 40,
                "ancestor_concept_id": 30,
                "min_levels_of_separation": 1,
                "max_levels_of_separation": 1,
            },
        )
    members = adapter.concept_set_members(
        [ConceptSetItem(30, include_descendants=True), ConceptSetItem(40)],
        domain_id="Drug",
        limit=10,
    )
    assert members.resolved_ids == [1, 2, 30]
    assert members.outside_domain == [(40, "Lab test", "Measurement")]
    assert members.outside_domain_total == 1


def test_concept_set_members_include_deep_descendants_present_in_concept(adapter):
    with adapter.engine.begin() as conn:
        conn.execute(
            Concept_Ancestor.__table__.insert(),
            [
                {
                    "descendant_concept_id": 3,
                    "ancestor_concept_id": 30,
                    "min_levels_of_separation": 12,
                    "max_levels_of_separation": 12,
                },
                {
                    "descendant_concept_id": 999,
                    "ancestor_concept_id": 30,
                    "min_levels_of_separation": 1,
                    "max_levels_of_separation": 1,
                },
            ],
        )
    members = adapter.concept_set_members(
        [ConceptSetItem(30, include_descendants=True)], domain_id=None, limit=10
    )
    assert 3 in members.resolved_ids
    assert 999 not in members.resolved_ids
    assert members.resolved_total == len(members.resolved_ids)


def test_concept_set_members_report_only_included_concepts_outside_the_domain(
    adapter,
):
    with adapter.engine.begin() as conn:
        conn.execute(
            Concept.__table__.insert(),
            {
                "concept_id": 40,
                "concept_name": "Lab test",
                "domain_id": "Measurement",
                "vocabulary_id": "RxNorm",
                "concept_class_id": "Clinical Drug",
                "standard_concept": "S",
                "concept_code": "40",
                "valid_start_date": date(2000, 1, 1),
                "valid_end_date": date(2099, 12, 31),
            },
        )
    members = adapter.concept_set_members(
        [
            ConceptSetItem(30, include_descendants=True),
            ConceptSetItem(40, is_excluded=True),
        ],
        domain_id="Drug",
        limit=10,
    )
    assert members.outside_domain == []
    assert members.outside_domain_total == 0
