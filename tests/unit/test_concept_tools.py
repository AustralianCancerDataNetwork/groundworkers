import asyncio
from unittest.mock import Mock

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent

from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.results import TOOL_RESPONSE_BUDGET_BYTES, fits_tool_budget
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.tools.concept_tools import register_concept_tools
from groundworkers.tools.resolver_tools import register_resolver_tools


def _concept(concept_id: int, *, name: str = "Demo concept") -> dict:
    return {
        "concept_id": concept_id,
        "concept_name": name,
        "concept_code": str(concept_id),
        "vocabulary_id": "SNOMED",
        "domain_id": "Condition",
        "concept_class_id": "Clinical Finding",
        "standard_concept": True,
        "valid_start_date": "2000-01-01",
        "valid_end_date": "2099-12-31",
        "invalid_reason": None,
    }


def _ground_result(
    concept_id: int, *, name: str, score: float, match_kind: str = "EXACT"
) -> dict:
    return {
        "concept_id": concept_id,
        "concept_name": name,
        "vocabulary_id": "SNOMED",
        "domain_id": "Condition",
        "concept_class_id": "Clinical Finding",
        "standard_concept": True,
        "match_kind": match_kind,
        "matched_label": name,
        "total_score": score,
        "relevance": score,
        "parsimony_penalty": 0.0,
        "broadness_bonus": 0.01,
        "embedding_score": None,
        "separation": 0,
        "standardized_from": None,
    }


class StubGraphAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple | dict]] = []

    def get_concept(self, concept_id: int):
        self.calls.append(("get_concept", (concept_id,)))
        if concept_id == 999:
            return None
        return _concept(concept_id)

    def get_concept_by_code(self, vocabulary_id: str, code: str):
        self.calls.append(("get_concept_by_code", (vocabulary_id, code)))
        if code == "missing":
            return []
        return [_concept(123, name="Matched concept")]

    def get_ancestors(self, concept_id: int, max_depth: int):
        self.calls.append(
            ("get_ancestors", {"concept_id": concept_id, "max_depth": max_depth})
        )
        return [
            {
                "concept_id": 2,
                "concept_name": "Parent",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "standard_concept": True,
                "depth": 1,
            },
            {
                "concept_id": 3,
                "concept_name": "Grandparent",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "standard_concept": True,
                "depth": 2,
            },
        ]

    def get_descendants(
        self,
        concept_id: int,
        max_depth: int,
        **kwargs,
    ):
        limit = kwargs.get("limit")
        offset = kwargs.get("offset", 0)
        concept_class_ids = kwargs.get("concept_class_ids")
        self.calls.append(
            (
                "get_descendants",
                {
                    "concept_id": concept_id,
                    "max_depth": max_depth,
                    "limit": limit,
                    "offset": offset,
                    "concept_class_ids": concept_class_ids,
                },
            )
        )
        if concept_id == 999:
            raise GroundworkersError("NOT_FOUND", "Concept 999 was not found")
        descendants = [_concept(10), _concept(20), _concept(30)]
        if limit is None:
            return descendants
        return {
            "descendants": descendants[offset : offset + limit],
            "total": len(descendants),
        }

    def map_to_standard(self, vocabulary_id: str, code: str) -> dict:
        self.calls.append(("map_to_standard", (vocabulary_id, code)))
        if code == "unknown":
            raise GroundworkersError(
                "NOT_FOUND", f"Concept {vocabulary_id}:{code} was not found"
            )
        source = _concept(123, name="Source concept")
        return {
            "source": source,
            "standard_concepts": [_concept(456, name="Standard concept")],
            "value_concepts": [],
            "other_links": [],
        }

    def get_edges(
        self,
        concept_id: int,
        *,
        limit: int,
        relationship_ids=None,
        predicate_kinds=None,
    ) -> dict:
        self.calls.append(
            (
                "get_edges",
                {
                    "concept_id": concept_id,
                    "limit": limit,
                    "relationship_ids": relationship_ids,
                    "predicate_kinds": predicate_kinds,
                },
            )
        )
        if concept_id == 999:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        return {
            "concept_id": concept_id,
            "outbound": [
                {
                    "relationship_id": "Is a",
                    "predicate_kind": "HIERARCHY",
                    "target_concept": _concept(200, name="Diabetes mellitus"),
                    "relationship_valid": True,
                }
            ],
            "inbound": [
                {
                    "relationship_id": "Subsumes",
                    "predicate_kind": "HIERARCHY",
                    "source_concept": _concept(50, name="T2DM subtype"),
                    "relationship_valid": True,
                }
            ],
            "total": 2,
            "returned": 2,
            "truncated": False,
            "direction_totals": {"outbound": 1, "inbound": 1},
            "relationship_counts": {
                "outbound": {"Is a": 1},
                "inbound": {"Subsumes": 1},
            },
        }

    def get_associations(
        self,
        concept_id,
        *,
        direction="out",
        predicate_subkinds=None,
        active_only=True,
        limit=50,
    ):
        self.calls.append(
            (
                "get_associations",
                {
                    "concept_id": concept_id,
                    "direction": direction,
                    "predicate_subkinds": predicate_subkinds,
                    "active_only": active_only,
                    "limit": limit,
                },
            )
        )
        if concept_id == 999:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        result = {"concept_id": concept_id, "predicate_kind": "Association"}
        if direction in ("out", "both"):
            result["outbound"] = [
                {
                    "relationship_id": "Has cytotox chemo Rx",
                    "predicate_subkind": "Therapeutic",
                    "target_concept": _concept(955632, name="fluorouracil"),
                    "relationship_valid": True,
                }
            ]
        if direction in ("in", "both"):
            result["inbound"] = []
        return result

    def get_extended_inheritance(
        self,
        concept_id,
        *,
        direction="out",
        predicate_subkinds=None,
        active_only=True,
        limit=50,
    ):
        self.calls.append(
            (
                "get_extended_inheritance",
                {
                    "concept_id": concept_id,
                    "direction": direction,
                    "predicate_subkinds": predicate_subkinds,
                    "active_only": active_only,
                    "limit": limit,
                },
            )
        )
        if concept_id == 999:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        result = {"concept_id": concept_id, "predicate_kind": "Hierarchy"}
        if direction in ("out", "both"):
            result["outbound"] = [
                {
                    "relationship_id": "Is a",
                    "predicate_subkind": "Taxonomic - up",
                    "target_concept": _concept(200, name="Diabetes mellitus"),
                    "relationship_valid": True,
                }
            ]
        if direction in ("in", "both"):
            result["inbound"] = []
        return result

    def get_neighbors(
        self,
        concept_id: int,
        max_depth: int,
        predicate_kinds: list[str] | None,
        max_nodes: int,
        include_edges: bool,
    ) -> dict:
        self.calls.append(
            (
                "get_neighbors",
                {
                    "concept_id": concept_id,
                    "max_depth": max_depth,
                    "predicate_kinds": predicate_kinds,
                    "max_nodes": max_nodes,
                    "include_edges": include_edges,
                },
            )
        )
        if concept_id == 999:
            raise GroundworkersError("NOT_FOUND", f"Concept {concept_id} was not found")
        if predicate_kinds and "BADKIND" in predicate_kinds:
            raise GroundworkersError(
                "INVALID_INPUT", "Unknown predicate_kind 'BADKIND'. Valid values: ..."
            )
        neighbors = [
            {
                "concept_id": 200,
                "concept_name": "Diabetes mellitus",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "concept_class_id": "Clinical Finding",
                "standard_concept": True,
            },
            {
                "concept_id": 201,
                "concept_name": "T2DM with complication",
                "vocabulary_id": "SNOMED",
                "domain_id": "Condition",
                "concept_class_id": "Clinical Finding",
                "standard_concept": True,
            },
        ]
        edges = (
            [
                {
                    "subject_id": concept_id,
                    "predicate_id": "Is a",
                    "predicate_kind": "HIERARCHY",
                    "object_id": 200,
                },
            ]
            if include_edges
            else []
        )
        return {
            "concept_id": concept_id,
            "neighbor_count": len(neighbors),
            "edge_count": len(edges),
            "neighbors": neighbors,
            "edges": edges,
            "terminated_early": False,
            "terminated_reason": None,
        }

    def find_path(
        self, source_id: int, target_id: int, max_depth: int, within_domain: bool = True
    ) -> dict:
        self.calls.append(
            (
                "find_path",
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "max_depth": max_depth,
                },
            )
        )
        if source_id == target_id:
            return {"found": True, "paths": [{"length": 0, "steps": []}]}
        if source_id == 999 or target_id == 999:
            return {"found": False, "paths": []}
        return {
            "found": True,
            "paths": [
                {
                    "length": 1,
                    "steps": [
                        {
                            "subject_id": source_id,
                            "subject_name": "Source",
                            "predicate": "Is a",
                            "predicate_kind": "HIERARCHY",
                            "object_id": target_id,
                            "object_name": "Target",
                        }
                    ],
                }
            ],
        }


class StubGroundingService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def ground(
        self,
        query: str,
        *,
        limit: int,
        domain: str | None,
        vocabulary_id: str | None,
        parent_ids: tuple[int, ...] | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_embedding: bool = True,
        question_concept_id: int | None = None,
    ) -> dict:
        self.calls.append(
            (
                "ground",
                {
                    "query": query,
                    "limit": limit,
                    "domain": domain,
                    "vocabulary_id": vocabulary_id,
                    "parent_ids": parent_ids,
                    "standard_only": standard_only,
                    "active_only": active_only,
                    "include_embedding": include_embedding,
                    "question_concept_id": question_concept_id,
                },
            )
        )
        all_results = [
            _ground_result(
                100, name="Type 2 diabetes mellitus", score=1.0, match_kind="EXACT"
            ),
            _ground_result(
                101, name="Diabetes mellitus type 2", score=0.8, match_kind="PARTIAL"
            ),
        ]
        return {
            "results": all_results[:limit],
            "status": "ok",
            "exhausted_tiers": ["exact"],
            "short_circuited": True,
            "grounding_explanation": {
                "matched_tier": all_results[0]["match_kind"],
                "used_embedding": False,
                "effective_parent_ids": list(parent_ids) if parent_ids else [],
                "parent_ids_source": "explicit" if parent_ids else "none",
                "standard_only": standard_only,
                "active_only": active_only,
            },
        }

    async def async_ground(self, query: str, **kwargs) -> dict:
        return self.ground(query, **kwargs)


def build_server(adapter, grounding_service=None) -> GroundworkersMCPServer:
    server = GroundworkersMCPServer("test-server")
    register_concept_tools(server, adapter)
    register_resolver_tools(server, grounding_service or StubGroundingService())
    return server


def call_path_tool(tool_name, method_name, paths):
    adapter = StubGraphAdapter()
    setattr(
        adapter,
        method_name,
        Mock(return_value={"found": True, "paths": paths}),
    )
    return build_server(adapter).call(tool_name, source_id=123, target_id=456)


@pytest.fixture
def wide_graph():
    graph = StubGraphAdapter()
    descendants = [
        {**_concept(1000 + index, name="é" * 500), "depth": 1 + index // 30}
        for index in range(90)
    ]
    graph.get_descendants = Mock(
        side_effect=lambda *args, offset, limit, **kwargs: {
            "descendants": descendants[offset : offset + limit],
            "total": len(descendants),
        }
    )
    edges = [
        {"subject_id": source, "object_id": target, "predicate_id": "Is a"}
        for source, target in ((100, 300), (300, 200), (200, 150), (150, 100))
    ]
    graph.get_neighbors = Mock(
        return_value={
            "concept_id": 100,
            "neighbor_count": 3,
            "edge_count": len(edges),
            "neighbors": [
                _concept(concept_id, name="é" * 12_000)
                for concept_id in (150, 200, 300)
            ],
            "edges": edges,
            "terminated_early": True,
            "terminated_reason": "max_nodes",
        }
    )
    graph.get_ancestors = Mock(return_value=descendants)
    relationship_rows = [
        {
            "relationship_id": "Maps to" if index < 5 else "Is a",
            "target_concept": _concept(2000 + index, name="é" * 500),
        }
        for index in range(60)
    ]
    graph.get_edges = Mock(
        return_value={
            "concept_id": 321,
            "outbound": relationship_rows,
            "inbound": relationship_rows[:10],
            "total": 70,
            "returned": 70,
            "truncated": False,
            "direction_totals": {"outbound": 60, "inbound": 10},
            "relationship_counts": {
                "outbound": {"Is a": 55, "Maps to": 5},
                "inbound": {"Is a": 5, "Maps to": 5},
            },
        }
    )
    return graph


def test_concept_get_with_valid_id_returns_expected_shape():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_get", concept_id=123)

    assert result["concept_id"] == 123
    assert result["concept_name"] == "Demo concept"
    assert adapter.calls == [("get_concept", (123,))]


def test_concept_get_with_unknown_id_returns_not_found_error():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_get", concept_id=999)

    assert result == {
        "error": True,
        "code": "NOT_FOUND",
        "message": "Concept 999 was not found",
        "retryable": False,
    }


def test_concept_ancestors_returns_depth_annotated_list():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_ancestors", concept_id=123, max_depth=5)

    assert result["concept_id"] == 123
    assert [item["depth"] for item in result["ancestors"]] == [1, 2]
    assert adapter.calls == [("get_ancestors", {"concept_id": 123, "max_depth": 5})]


def test_concept_descendants_returns_limited_page_with_total_and_scope():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    first = server.call(
        "concept_descendants", concept_id=321, max_depth=3, limit=2, offset=0
    )
    second = server.call(
        "concept_descendants", concept_id=321, max_depth=3, limit=2, offset=2
    )
    unpaged = server.call(
        "concept_descendants", concept_id=321, max_depth=3, limit=500, offset=0
    )

    assert [row["concept_id"] for row in first["descendants"]] == [10, 20]
    assert first["total"] == unpaged["total"] == 3
    assert first["returned"] == 2
    assert first["truncated"] is True
    assert first["next_offset"] == 2
    assert first["size_limited"] is False
    assert first["limit"] == 2
    assert first["offset"] == 0
    assert first["max_depth"] == 3
    assert [row["concept_id"] for row in second["descendants"]] == [30]
    assert second["truncated"] is False
    assert second["next_offset"] is None
    assert {row["concept_id"] for row in first["descendants"]}.isdisjoint(
        row["concept_id"] for row in second["descendants"]
    )
    assert [
        row["concept_id"] for page in (first, second) for row in page["descendants"]
    ] == [row["concept_id"] for row in unpaged["descendants"]]
    assert [call[1]["limit"] for call in adapter.calls] == [2, 2, 500]


def test_concept_descendants_size_limited_page_continues_at_next_offset(wide_graph):
    server = build_server(wide_graph)
    page = server.call("concept_descendants", concept_id=321, limit=500, offset=7)

    assert page["size_limited"] is True
    assert page["truncated"] is True
    assert page["returned"] == len(page["descendants"]) < 83
    assert page["next_offset"] == 7 + page["returned"]
    following = server.call(
        "concept_descendants", concept_id=321, limit=500, offset=page["next_offset"]
    )
    rows = page["descendants"] + following["descendants"]
    assert [row["concept_id"] for row in rows] == list(range(1007, 1090))
    assert following["next_offset"] is None


def test_concept_ancestors_size_limit_drops_the_farthest_ancestors(wide_graph):
    result = build_server(wide_graph).call(
        "concept_ancestors", concept_id=321, max_depth=20
    )

    assert result["size_limited"] is True
    assert result["selection_complete"] is False
    assert result["total"] == 90
    assert result["returned"] == len(result["ancestors"]) < 90
    assert [row["concept_id"] for row in result["ancestors"]] == list(
        range(1000, 1000 + result["returned"])
    )


def test_concept_ancestors_within_budget_reports_a_complete_selection():
    result = build_server(StubGraphAdapter()).call("concept_ancestors", concept_id=321)

    assert result["size_limited"] is False
    assert result["selection_complete"] is True
    assert result["returned"] == result["total"] == len(result["ancestors"])


def test_concept_relationships_size_limit_caps_both_directions_equally(wide_graph):
    result = build_server(wide_graph).call(
        "concept_relationships", concept_id=321, limit=500
    )

    outbound, inbound = result["outbound"], result["inbound"]
    cap = len(outbound)
    assert 10 < cap < 60
    assert [row["target_concept"]["concept_id"] for row in outbound] == list(
        range(2000, 2000 + cap)
    )
    assert len(inbound) == 10
    assert outbound[0]["relationship_id"] == "Maps to"
    assert result["returned"] == cap + 10
    assert result["truncated"] is True
    assert result["size_limited"] is True
    assert result["direction_totals"] == {"outbound": 60, "inbound": 10}


def test_concept_descendants_filters_and_echoes_concept_classes():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call(
        "concept_descendants",
        concept_id=321,
        concept_class_ids=["Clinical Finding"],
    )

    assert result["concept_class_ids"] == ["Clinical Finding"]
    assert result["total"] == 3
    assert adapter.calls[-1][1]["concept_class_ids"] == ["Clinical Finding"]


def test_concept_descendants_unknown_concept_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_descendants", concept_id=999)

    assert (result["error"], result["code"]) == (True, "NOT_FOUND")


def test_concept_descendants_schema_rejects_out_of_range_paging_values(monkeypatch):
    adapter = StubGraphAdapter()
    server = build_server(adapter)
    captured = {}
    monkeypatch.setattr(FastMCP, "run", lambda app, **kwargs: captured.update(app=app))
    server.run()

    async def run():
        async with create_connected_server_and_client_session(
            captured["app"]
        ) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            schema = tools["concept_descendants"].inputSchema["properties"]
            assert schema["limit"]["minimum"] == 1
            assert schema["limit"]["maximum"] == 500
            assert schema["offset"]["minimum"] == 0
            assert schema["max_depth"]["minimum"] == 1
            assert schema["max_depth"]["maximum"] == 10
            class_list_schema = schema["concept_class_ids"]["anyOf"][0]
            assert class_list_schema["minItems"] == 1
            assert class_list_schema["maxItems"] == 20
            for args in (
                {"concept_id": 321, "limit": 0},
                {"concept_id": 321, "limit": 501},
                {"concept_id": 321, "offset": -1},
                {"concept_id": 321, "max_depth": 0},
                {"concept_id": 321, "max_depth": 11},
                {"concept_id": 321, "concept_class_ids": []},
                {"concept_id": 321, "concept_class_ids": [""]},
                {"concept_id": 321, "concept_class_ids": ["Class"] * 21},
            ):
                result = await client.call_tool("concept_descendants", args)
                assert result.isError

    asyncio.run(run())
    assert adapter.calls == []


def test_concept_ancestors_rejects_out_of_range_depth():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_ancestors", concept_id=123, max_depth=999)
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


@pytest.mark.parametrize("concept_id", [0, MAX_OMOP_CONCEPT_ID + 1])
def test_concept_get_rejects_concept_id_outside_omop_range(concept_id):
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_get", concept_id=concept_id)

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_by_code_rejects_empty_vocabulary_id():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_by_code", vocabulary_id="  ", concept_code="C34")

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_by_code_not_found_has_recovery_hint():
    server = build_server(StubGraphAdapter())

    result = server.call(
        "concept_by_code", vocabulary_id="test", concept_code="missing"
    )

    assert result == {
        "error": True,
        "code": "NOT_FOUND",
        "message": "Concept test:missing was not found",
        "hint": (
            "No concept has that code in that vocabulary. If the code was recalled "
            "from memory rather than seen in the source or a tool result, search "
            "by meaning with concept_candidate_bundle instead."
        ),
        "retryable": False,
    }


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("concept_by_code", {"vocabulary_id": "", "concept_code": "missing"}),
        ("concept_by_code", {"vocabulary_id": "test", "concept_code": ""}),
        ("concept_get", {"concept_id": 999}),
        ("concept_get", {"concept_id": 0}),
    ],
)
def test_other_lookup_errors_have_no_recovery_hint(tool, arguments):
    result = build_server(StubGraphAdapter()).call(tool, **arguments)
    assert result["error"]
    assert "hint" not in result


def test_backend_not_found_error_has_no_recovery_hint(monkeypatch):
    adapter = StubGraphAdapter()
    error = GroundworkersError("NOT_FOUND", "Synthetic backend error")
    assert "hint" not in error.to_dict()
    monkeypatch.setattr(adapter, "get_concept_by_code", Mock(side_effect=error))

    result = build_server(adapter).call(
        "concept_by_code", vocabulary_id="test", concept_code="missing"
    )

    assert result == error.to_dict()


def test_concept_by_code_always_returns_list_shape():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call(
        "concept_by_code", vocabulary_id="SNOMED", concept_code="valid"
    )

    assert "concepts" in result
    assert isinstance(result["concepts"], list)
    assert result["concepts"][0]["concept_name"] == "Matched concept"


def test_concept_by_code_returns_all_shared_code_matches():
    adapter = StubGraphAdapter()
    adapter.get_concept_by_code = Mock(
        return_value=[_concept(123, name="First"), _concept(456, name="Second")]
    )

    result = build_server(adapter).call(
        "concept_by_code", vocabulary_id="SNOMED", concept_code="shared"
    )

    assert [concept["concept_id"] for concept in result["concepts"]] == [123, 456]


# ---------------------------------------------------------------------------
# concept_ground — updated interface
# ---------------------------------------------------------------------------


def test_concept_ground_empty_query_returns_invalid_input(caplog):
    adapter = StubGraphAdapter()
    grounding = StubGroundingService()
    server = build_server(adapter, grounding)

    result = server.call("concept_ground", query="   ")

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert grounding.calls == []
    assert "concept_ground tool failed" in caplog.text
    assert "code=INVALID_INPUT" in caplog.text


def test_concept_ground_valid_query_returns_results_and_explanation(caplog):
    adapter = StubGraphAdapter()
    server = build_server(adapter, StubGroundingService())

    query = "diabetes  " + "x" * 140
    with caplog.at_level("INFO", logger="groundworkers.tools.resolver_tools"):
        result = server.call("concept_ground", query=query, limit=5)

    assert result["query"] == query
    assert "results" in result
    assert "grounding_explanation" in result
    explanation = result["grounding_explanation"]
    assert "matched_tier" in explanation
    assert "used_embedding" in explanation
    assert "effective_parent_ids" in explanation
    assert "parent_ids_source" in explanation
    start, done = [
        record
        for record in caplog.records
        if record.name == "groundworkers.tools.resolver_tools"
    ]
    assert "concept_ground tool start" in start.message
    assert "concept_ground tool done" in done.message
    assert "duration_ms=" in done.message
    for record in (start, done):
        assert record.args[0] == "diabetes " + "x" * 108 + "..."


def test_concept_ground_results_include_scoring_fields():
    adapter = StubGraphAdapter()
    server = build_server(adapter, StubGroundingService())

    result = server.call("concept_ground", query="diabetes", limit=5)

    for r in result["results"]:
        assert "total_score" in r
        assert "relevance" in r
        assert "parsimony_penalty" in r
        assert "broadness_bonus" in r
        assert "separation" in r
        assert "embedding_score" in r
        assert "matched_label" in r
        assert "standardized_from" in r


def test_concept_ground_results_sorted_by_score():
    adapter = StubGraphAdapter()
    server = build_server(adapter, StubGroundingService())

    result = server.call("concept_ground", query="diabetes", limit=5)

    scores = [r["total_score"] for r in result["results"]]
    assert scores == sorted(scores, reverse=True)


def test_concept_ground_exact_match_appears_first():
    adapter = StubGraphAdapter()
    server = build_server(adapter, StubGroundingService())

    result = server.call("concept_ground", query="Type 2 diabetes mellitus", limit=5)

    assert result["results"][0]["match_kind"] == "EXACT"


def test_concept_ground_passes_parent_ids_to_adapter():
    adapter = StubGraphAdapter()
    grounding = StubGroundingService()
    server = build_server(adapter, grounding)

    server.call("concept_ground", query="diabetes", parent_ids=[4002649, 443238])

    call = grounding.calls[0]
    assert call[0] == "ground"
    assert call[1]["parent_ids"] == (4002649, 443238)


def test_concept_ground_explanation_reflects_explicit_parent_ids():
    adapter = StubGraphAdapter()
    server = build_server(adapter, StubGroundingService())

    result = server.call("concept_ground", query="diabetes", parent_ids=[4002649])

    assert result["grounding_explanation"]["parent_ids_source"] == "explicit"
    assert 4002649 in result["grounding_explanation"]["effective_parent_ids"]


@pytest.mark.parametrize("invalid_id", [-1, MAX_OMOP_CONCEPT_ID + 1])
def test_concept_ground_rejects_parent_ids_outside_omop_range(invalid_id):
    adapter = StubGraphAdapter()
    grounding = StubGroundingService()
    server = build_server(adapter, grounding)

    result = server.call(
        "concept_ground", query="diabetes", parent_ids=[4002649, invalid_id]
    )

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert grounding.calls == []


def test_concept_ground_without_parent_ids_passes_none_to_adapter():
    adapter = StubGraphAdapter()
    grounding = StubGroundingService()
    server = build_server(adapter, grounding)

    server.call("concept_ground", query="diabetes")

    call = grounding.calls[0]
    assert call[1]["parent_ids"] is None


def test_concept_ground_empty_parent_ids_passes_none_to_adapter():
    grounding = StubGroundingService()
    server = build_server(StubGraphAdapter(), grounding)

    server.call("concept_ground", query="diabetes", parent_ids=[])

    assert grounding.calls[0][1]["parent_ids"] is None


# ---------------------------------------------------------------------------
# concept_neighbors
# ---------------------------------------------------------------------------


def test_concept_neighbors_returns_expected_shape():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_neighbors", concept_id=100)

    assert result["concept_id"] == 100
    assert "neighbors" in result
    assert "edges" in result
    assert "neighbor_count" in result
    assert "edge_count" in result
    assert "terminated_early" in result
    assert "terminated_reason" in result


def test_concept_neighbors_unknown_concept_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_neighbors", concept_id=999)

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"


def test_concept_neighbors_rejects_non_positive_id():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_neighbors", concept_id=0)

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_neighbors_passes_bounded_max_depth():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    server.call("concept_neighbors", concept_id=100, max_depth=4)

    call = adapter.calls[0]
    assert call[1]["max_depth"] == 4


def test_concept_neighbors_passes_bounded_max_nodes():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    server.call("concept_neighbors", concept_id=100, max_nodes=2)

    call = adapter.calls[0]
    assert call[1]["max_nodes"] == 2


def test_concept_neighbors_passes_predicate_kinds_to_adapter():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    server.call("concept_neighbors", concept_id=100, predicate_kinds=["HIERARCHY"])

    call = adapter.calls[0]
    assert call[1]["predicate_kinds"] == ["HIERARCHY"]


def test_concept_neighbors_invalid_predicate_kind_returns_error():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call(
        "concept_neighbors", concept_id=100, predicate_kinds=["BADKIND"]
    )

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"


def test_concept_neighbors_include_edges_false_preserves_traversal_count():
    result = build_server(StubGraphAdapter()).call(
        "concept_neighbors", concept_id=100, include_edges=False
    )

    assert result["edges"] == []
    assert result["edge_count"] == 1


@pytest.mark.parametrize("include_edges", [True, False])
def test_concept_neighbors_size_limit_keeps_closest_nodes(wide_graph, include_edges):
    server = build_server(wide_graph)

    result = server.call(
        "concept_neighbors", concept_id=100, max_nodes=500, include_edges=include_edges
    )

    assert [row["concept_id"] for row in result["neighbors"]] == [300, 200]
    assert result["neighbor_count"] == 2
    assert result["edge_count"] == 4
    assert result["terminated_early"] is True
    assert result["terminated_reason"] == "response_size"
    assert [(edge["subject_id"], edge["object_id"]) for edge in result["edges"]] == (
        [(100, 300), (300, 200)] if include_edges else []
    )


def test_graph_tool_mcp_text_responses_fit_budget(wide_graph, monkeypatch):
    server = build_server(wide_graph)
    captured: list[FastMCP] = []
    monkeypatch.setattr(FastMCP, "run", lambda app, **kwargs: captured.append(app))
    server.run()

    async def run():
        async with create_connected_server_and_client_session(captured[0]) as client:
            for tool, args in (
                ("concept_descendants", {"concept_id": 321, "limit": 500}),
                ("concept_neighbors", {"concept_id": 100, "max_nodes": 500}),
                ("concept_ancestors", {"concept_id": 321, "max_depth": 20}),
                ("concept_relationships", {"concept_id": 321, "limit": 500}),
            ):
                result = await client.call_tool(tool, args)
                assert result.isError is False
                (content,) = result.content
                assert isinstance(content, TextContent)
                assert (
                    0 < len(content.text.encode("utf-8")) <= TOOL_RESPONSE_BUDGET_BYTES
                )

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Existing edge/path/map tests (unchanged)
# ---------------------------------------------------------------------------


def test_concept_relationships_unknown_concept_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_relationships", concept_id=999)

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"
    assert adapter.calls[0][0] == "get_edges"
    assert adapter.calls[0][1]["concept_id"] == 999


_VALID_PREDICATE_KINDS = {
    "HIERARCHY",
    "IDENTITY",
    "COMPOSITION",
    "ASSOCIATION",
    "ATTRIBUTE",
}


def test_concept_relationships_known_concept_returns_edge_structure():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_relationships", concept_id=123)

    assert result["concept_id"] == 123
    assert result["direction_totals"] == {"outbound": 1, "inbound": 1}
    assert result["relationship_counts"] == {
        "outbound": {"Is a": 1},
        "inbound": {"Subsumes": 1},
    }
    assert result["total"] == 2
    assert result["returned"] == 2
    assert result["truncated"] is False
    assert "inbound" in result
    assert "outbound" in result
    for edge in result["outbound"]:
        assert edge["predicate_kind"] in _VALID_PREDICATE_KINDS
    for edge in result["inbound"]:
        assert edge["predicate_kind"] in _VALID_PREDICATE_KINDS


def test_concept_relationships_passes_filters_and_limit_to_service():
    adapter = StubGraphAdapter()
    response = {
        "concept_id": 123,
        "outbound": [],
        "inbound": [],
        "total": 0,
        "returned": 0,
        "truncated": False,
        "direction_totals": {"outbound": 0, "inbound": 0},
        "relationship_counts": {"outbound": {}, "inbound": {}},
    }

    def get_edges(_concept_id, *, limit, relationship_ids, predicate_kinds):
        adapter.calls.append(
            (
                "get_edges_args",
                {
                    "limit": limit,
                    "relationship_ids": relationship_ids,
                    "predicate_kinds": predicate_kinds,
                },
            )
        )
        return response

    adapter.get_edges = get_edges
    server = build_server(adapter)
    result = server.call(
        "concept_relationships",
        concept_id=123,
        limit=1,
        relationship_ids=["Is a"],
        predicate_kinds=["HIERARCHY"],
    )
    assert result == {**response, "size_limited": False}
    assert adapter.calls[-1] == (
        "get_edges_args",
        {
            "limit": 1,
            "relationship_ids": ["Is a"],
            "predicate_kinds": ["HIERARCHY"],
        },
    )


def test_concept_path_same_source_and_target_returns_empty_steps():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_path", source_id=123, target_id=123)

    assert result["found"] is True
    assert len(result["paths"]) == 1
    assert result["paths"][0]["steps"] == []
    assert result["paths"][0]["length"] == 0


def test_concept_path_no_path_found_returns_found_false():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_path", source_id=1, target_id=999)

    assert result["found"] is False
    assert result["paths"] == []


@pytest.mark.parametrize(
    ("tool_name", "method_name"),
    [
        ("concept_path", "find_path"),
        ("concept_equivalency_path", "find_equivalency_path"),
    ],
)
def test_path_reply_drops_whole_paths_to_fit_budget(tool_name, method_name):
    paths = [
        {
            "length": 1 + index // 7,
            "steps": [
                {
                    "subject_id": index * 10 + step,
                    "subject_name": f"path-{index}-" + "x" * 800,
                    "predicate": "Is a",
                    "predicate_kind": "HIERARCHY",
                    "object_id": index * 10 + step + 1,
                    "object_name": f"path-{index}-" + "y" * 800,
                }
                for step in range(1 + index // 7)
            ],
        }
        for index in range(20)
    ]
    result = call_path_tool(tool_name, method_name, paths)

    assert fits_tool_budget(result)
    assert result["size_limited"] is True
    assert result["returned"] < result["total"] == len(paths)
    assert result["paths"] == paths[: result["returned"]]
    assert [path["length"] for path in result["paths"]] == sorted(
        path["length"] for path in result["paths"]
    )
    assert all(len(path["steps"]) == path["length"] for path in result["paths"])


@pytest.mark.parametrize(
    ("tool_name", "method_name"),
    [
        ("concept_path", "find_path"),
        ("concept_equivalency_path", "find_equivalency_path"),
    ],
)
def test_path_reply_that_fits_keeps_all_paths(tool_name, method_name):
    paths = [
        {"length": 0, "steps": []},
        {"length": 1, "steps": [{"subject_id": 123, "object_id": 456}]},
    ]
    result = call_path_tool(tool_name, method_name, paths)

    assert result["paths"] == paths
    assert result["size_limited"] is False
    assert result["returned"] == result["total"] == len(paths)


@pytest.mark.parametrize(
    ("tool_name", "method_name"),
    [
        ("concept_path", "find_path"),
        ("concept_equivalency_path", "find_equivalency_path"),
    ],
)
def test_path_reply_returns_bounded_error_when_no_path_fits(tool_name, method_name):
    paths = [
        {
            "length": 1,
            "steps": [{"subject_name": "x" * TOOL_RESPONSE_BUDGET_BYTES}],
        }
    ]
    result = call_path_tool(tool_name, method_name, paths)

    assert result["error"] is True
    assert result["code"] == "QUERY_ERROR"
    assert fits_tool_budget(result)


def test_concept_map_to_standard_unknown_code_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call(
        "concept_map_to_standard", vocabulary_id="ICD10CM", concept_code="unknown"
    )

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"


def test_concept_map_to_standard_returns_source_and_standard_concepts():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call(
        "concept_map_to_standard", vocabulary_id="ICD10CM", concept_code="E11.9"
    )

    assert "source" in result
    assert "standard_concepts" in result
    assert "value_concepts" in result
    assert "other_links" in result
    assert isinstance(result["standard_concepts"], list)


# --- concept_associations ---


def test_concept_associations_returns_expected_shape():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_associations", concept_id=35806596)

    assert result["concept_id"] == 35806596
    assert result["predicate_kind"] == "Association"
    assert result["outbound"][0]["relationship_id"] == "Has cytotox chemo Rx"
    assert result["outbound"][0]["target_concept"]["standard_concept"] is True
    assert result["outbound"][0]["relationship_valid"] is True
    assert adapter.calls[0][0] == "get_associations"


def test_concept_associations_passes_filters_and_bounded_limit():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    server.call(
        "concept_associations",
        concept_id=1,
        direction="both",
        predicate_subkinds=["Therapeutic"],
        active_only=False,
        limit=200,
    )

    call = adapter.calls[0][1]
    assert call["direction"] == "both"
    assert call["predicate_subkinds"] == ["Therapeutic"]
    assert call["active_only"] is False
    assert call["limit"] == 200


def test_concept_associations_rejects_bad_direction():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_associations", concept_id=1, direction="sideways")

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_associations_rejects_non_positive_id():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_associations", concept_id=0)

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_associations_unknown_concept_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_associations", concept_id=999)

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"


# --- concept_extended_inheritance (distinct from strict concept_ancestor traversal) ---


def test_concept_extended_inheritance_uses_its_own_method_not_ancestors():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_extended_inheritance", concept_id=1)

    assert result["predicate_kind"] == "Hierarchy"
    assert result["outbound"][0]["predicate_subkind"] == "Taxonomic - up"
    called = [c[0] for c in adapter.calls]
    assert "get_extended_inheritance" in called
    # It must NOT fall back to the concept_ancestor closure.
    assert "get_ancestors" not in called


def test_concept_extended_inheritance_rejects_bad_direction():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_extended_inheritance", concept_id=1, direction="up")

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert adapter.calls == []


def test_concept_extended_inheritance_unknown_concept_returns_not_found():
    adapter = StubGraphAdapter()
    server = build_server(adapter)

    result = server.call("concept_extended_inheritance", concept_id=999)

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"
