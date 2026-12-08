from __future__ import annotations

from groundworkers.services.graph import GraphService


class HierarchyAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int | tuple[int, ...]]] = []
        self._parents = {
            10: (20, 30),
            20: (40,),
            30: (40, 50),
            40: (),
            50: (),
        }
        self._views = {
            concept_id: {
                "concept_id": concept_id,
                "concept_name": f"Concept {concept_id}",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "concept_class_id": "Clinical Finding",
                "standard_concept": True,
                "invalid_reason": "U" if concept_id == 20 else None,
            }
            for concept_id in (10, 20, 30, 40, 50)
        }

    def get_concept(self, concept_id: int):
        self.calls.append(("get_concept", concept_id))
        return self._views.get(concept_id)

    def parents(self, concept_id: int) -> tuple[int, ...]:
        self.calls.append(("parents", concept_id))
        return self._parents.get(concept_id, ())

    def ancestor_rows(self, concept_ids, *, max_separation=None):
        stored = [(10, 20, 1), (10, 30, 1), (10, 40, 2), (10, 50, 2)]
        return [
            {
                "descendant_concept_id": cid,
                "ancestor_concept_id": aid,
                "min_levels_of_separation": depth,
                "max_levels_of_separation": depth,
            }
            for cid, aid, depth in stored
            if cid in concept_ids
            and (max_separation is None or depth <= max_separation)
        ]

    def concept_views(self, concept_ids: tuple[int, ...], *, strict=False):
        self.calls.append(("concept_views", concept_ids))
        return {concept_id: self._views[concept_id] for concept_id in concept_ids}

    def traverse_neighborhood(self, concept_id: int, **_kwargs):
        return {
            "neighbor_ids": [20],
            "edges": [],
            "edge_count": 0,
            "terminated_reason": None,
        }


def test_get_ancestors_returns_shallowest_depths_in_monotonic_order() -> None:
    adapter = HierarchyAdapter()
    service = GraphService(adapter)

    ancestors = service.get_ancestors(10, max_depth=5)

    assert [item["concept_id"] for item in ancestors] == [20, 30, 40, 50]
    assert [item["depth"] for item in ancestors] == [1, 1, 2, 2]
    assert [item["depth"] for item in ancestors] == sorted(
        item["depth"] for item in ancestors
    )
    assert ("concept_views", (10, 20, 30, 40, 50)) in adapter.calls


def test_get_ancestors_respects_max_depth() -> None:
    adapter = HierarchyAdapter()
    service = GraphService(adapter)

    ancestors = service.get_ancestors(10, max_depth=1)

    assert [item["concept_id"] for item in ancestors] == [20, 30]
    assert [item["depth"] for item in ancestors] == [1, 1]


def test_get_neighbors_reports_concept_invalid_reason():
    service = GraphService(HierarchyAdapter())

    result = service.get_neighbors(10, 1, None, 10, include_edges=False)

    assert result["neighbors"][0]["invalid_reason"] == "U"


def test_map_to_standard_separates_value_targets_from_other_identity_links():
    source = {
        "concept_id": 1,
        "concept_name": "Source",
        "vocabulary_id": "LOINC",
        "concept_code": "x",
        "standard_concept": False,
    }
    concepts = {
        2: {"concept_id": 2, "concept_name": "Standard mapping", "standard_concept": "S"},
        3: {"concept_id": 3, "concept_name": "Value concept", "standard_concept": "S"},
        4: {"concept_id": 4, "concept_name": "Unit concept", "standard_concept": "S"},
        5: {"concept_id": 5, "concept_name": "Equivalent", "standard_concept": "S"},
    }

    class MappingAdapter:
        def get_concept_by_code(self, vocabulary_id, code):
            assert (vocabulary_id, code) == ("LOINC", "x")
            return [source]

        def edges(
            self, concept_id, *, direction, active_only, predicate_kinds=None, relationship_ids=None
        ):
            assert concept_id == 1
            assert direction == "out" and active_only is True
            assert predicate_kinds is None and relationship_ids is None
            rows = [
                {"predicate_id": "Maps to", "predicate_kind": "IDENTITY", "object_id": 2},
                {"predicate_id": "Maps to value", "predicate_kind": "ASSOCIATION", "object_id": 3},
                {"predicate_id": "Maps to unit", "predicate_kind": "ASSOCIATION", "object_id": 4},
                {"predicate_id": "LOINC - SNOMED eq", "predicate_kind": "ASSOCIATION", "object_id": 5},
            ]
            return rows

        def concept_views(self, concept_ids):
            return {concept_id: concepts[concept_id] for concept_id in concept_ids}

    result = GraphService(MappingAdapter()).map_to_standard("LOINC", "x")

    assert [row["concept_id"] for row in result["standard_concepts"]] == [2]
    assert result["value_concepts"] == [
        {"relationship_id": "Maps to value", "target_concept": concepts[3]},
        {"relationship_id": "Maps to unit", "target_concept": concepts[4]},
    ]
    assert result["other_links"] == []


def test_get_edges_names_relationship_row_validity_explicitly():
    class EdgeAdapter:
        def get_concept(self, concept_id):
            return {"concept_id": concept_id, "concept_name": "Seed"}

        def edges(self, concept_id, *, direction, predicate_kinds=None, relationship_ids=None, active_only):
            other_id = 2 if direction == "out" else 3
            return [
                {
                    "predicate_id": "Is a" if direction == "out" else "Subsumes",
                    "predicate_kind": "HIERARCHY",
                    "object_id": other_id if direction == "out" else None,
                    "subject_id": other_id if direction == "in" else None,
                    "valid": True,
                }
            ]

        def concept_views(self, concept_ids):
            return {
                concept_id: {
                    "concept_id": concept_id,
                    "concept_name": f"Concept {concept_id}",
                    "vocabulary_id": "SNOMED",
                    "domain_id": "Condition",
                    "concept_code": str(concept_id),
                    "concept_class_id": "Clinical Finding",
                    "standard_concept": True,
                    "classification_concept": False,
                    "is_active": True,
                    "valid_start_date": "2000-01-01",
                    "invalid_reason": None,
                    "valid_end_date": "2099-12-31",
                }
                for concept_id in concept_ids
            }

    result = GraphService(EdgeAdapter()).get_edges(1, limit=5)

    assert result["outbound"][0]["relationship_valid"] is True
    assert result["outbound"][0]["target_concept"]["standard_concept"] is True
    assert result["outbound"][0]["target_concept"]["valid_end_date"] == "2099-12-31"
    assert "valid" not in result["outbound"][0]
    assert result["inbound"][0]["relationship_valid"] is True
    assert result["inbound"][0]["source_concept"]["standard_concept"] is True
    assert "valid" not in result["inbound"][0]
    assert result["outbound"][0]["target_concept"] == {
        "concept_id": 2,
        "concept_name": "Concept 2",
        "vocabulary_id": "SNOMED",
        "domain_id": "Condition",
        "concept_code": "2",
        "concept_class_id": "Clinical Finding",
        "standard_concept": True,
        "classification_concept": False,
        "is_active": True,
        "valid_start_date": "2000-01-01",
        "valid_end_date": "2099-12-31",
        "invalid_reason": None,
    }
    assert result["inbound"][0]["source_concept"]["concept_id"] == 3


def test_get_edges_passes_named_relationship_filter_to_adapter():
    calls = []

    class MetadataAdapter:
        def get_concept(self, concept_id):
            return {"concept_id": concept_id}

        def edges(
            self, concept_id, *, direction, predicate_kinds=None,
            relationship_ids=None, active_only,
        ):
            calls.append((direction, relationship_ids, predicate_kinds))
            return []

        def concept_views(self, concept_ids):
            return {}

    GraphService(MetadataAdapter()).get_edges(
        1, limit=10, relationship_ids=["Has Module"]
    )

    assert calls == [
        ("out", ["Has Module"], None),
        ("in", ["Has Module"], None),
    ]


def test_get_edges_prioritizes_mapping_before_alphabetical_page_limit():
    class MappingFirstAdapter:
        def get_concept(self, concept_id):
            return {"concept_id": concept_id}

        def edges(self, concept_id, *, direction, predicate_kinds=None, relationship_ids=None, active_only):
            if direction == "in":
                return []
            rows = [
                {"predicate_id": "Has brand name", "predicate_kind": "ATTRIBUTE",
                 "object_id": index, "valid": True}
                for index in range(1, 4)
            ]
            rows.append({"predicate_id": "Maps to", "predicate_kind": "IDENTITY",
                         "object_id": 9, "valid": True})
            return rows

        def concept_views(self, concept_ids):
            return {
                cid: {
                    "concept_id": cid, "concept_name": f"C{cid}",
                    "vocabulary_id": "RxNorm", "domain_id": "Drug",
                }
                for cid in concept_ids
            }

    result = GraphService(MappingFirstAdapter()).get_edges(1503297, limit=1)

    assert result["outbound"][0]["relationship_id"] == "Maps to"
