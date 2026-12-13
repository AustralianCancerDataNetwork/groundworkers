import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic_core import to_json

from groundworkers.base.errors import GroundworkersError
from groundworkers.base.results import TOOL_RESPONSE_BUDGET_BYTES
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.tools.mapping_tools import register_mapping_tools
from groundworkers.tools.search_tools import register_search_tools

CANDIDATE_OPTIONAL_ARGS = {
    "domain_id": "Condition",
    "vocabulary_id": "SNOMED",
    "standard_only": True,
    "include_synonyms": False,
    "include_embedding": False,
    "per_channel_limit": 5,
    "overall_limit": 12,
}


class StubMappingService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def concept_search_normalized(self, query: str, **kwargs):
        self.calls.append(("concept_search_normalized", {"query": query, **kwargs}))
        return {
            "query": query.strip(),
            "normalized_query": "demo",
            "results": [],
            "status": "no_match",
            "normalization_profile": "verbatim",
            "normalization_steps": [],
            "plan": "indexed",
        }

    def concept_candidate_bundle(self, query: str, **kwargs):
        self.calls.append(("concept_candidate_bundle", {"query": query, **kwargs}))
        return {
            "query": query.strip(),
            "channels": {},
            "candidate_union": [],
            "standardized_candidates": [],
            "constraints": {},
            "status": "no_match",
            "warnings": [],
        }

    async def async_concept_candidate_bundle(self, query: str, **kwargs):
        return self.concept_candidate_bundle(query, **kwargs)

    def concept_nearest_standard_ancestor(self, **kwargs):
        self.calls.append(("concept_nearest_standard_ancestor", kwargs))
        return {
            "status": "ok",
            "selected_parent": {"concept_id": 1},
            "seed_candidates": [],
            "selection_reason": "test",
            "alternative_parents": [],
        }

    async def async_concept_nearest_standard_ancestor(self, **kwargs):
        return self.concept_nearest_standard_ancestor(**kwargs)

    def concept_mapping_context(self, concept_id: int, **kwargs):
        self.calls.append(
            ("concept_mapping_context", {"concept_id": concept_id, **kwargs})
        )
        return {"concept": {"concept_id": concept_id}}

    def concept_map_to_value(self, vocabulary_id: str, concept_code: str):
        self.calls.append(
            (
                "concept_map_to_value",
                {"vocabulary_id": vocabulary_id, "concept_code": concept_code},
            )
        )
        return {"source_concept": {"concept_id": 1}, "maps_to_value": []}

    def concept_resolve_mapping_expression(self, items, **kwargs):
        self.calls.append(
            ("concept_resolve_mapping_expression", {"items": items, **kwargs})
        )
        return {
            "status": "no_match",
            "expression_items": [],
            "resolved_concept_ids": [],
            "resolved_concepts": [],
            "excluded_concepts": [],
            "counts": {"resolved": 0, "excluded": 0},
        }

    def mapping_evaluate_candidates(
        self, predicted_mappings, reference_mappings, **kwargs
    ):
        self.calls.append(
            (
                "mapping_evaluate_candidates",
                {
                    "predicted_mappings": predicted_mappings,
                    "reference_mappings": reference_mappings,
                    **kwargs,
                },
            )
        )
        return {"summary_metrics": {"accuracy": 1.0}}


def build_server(service=None) -> GroundworkersMCPServer:
    server = GroundworkersMCPServer("test-server")
    register_mapping_tools(server, service or StubMappingService())
    return server


@pytest.mark.parametrize(
    "channel_names", [(), ("exact",), ("exact", "normalized", "fulltext", "embedding")]
)
def test_candidate_bundle_mcp_counts_channels_without_changing_service_output(
    monkeypatch, channel_names
):
    channels = {
        "exact": {"available": True, "results": [{}, {}], "retrieval_notes": ["exact"]},
        "normalized": {"available": True, "results": [{}], "retrieval_notes": []},
        "fulltext": {"available": True, "results": [], "retrieval_notes": []},
        "embedding": {
            "available": False,
            "results": [],
            "retrieval_notes": [],
            "requested": 5,
            "returned": 0,
            "dropped_not_in_vocabulary": 3,
        },
    }
    full_result = {
        "query": "demo",
        "status": "ok",
        "channels": {name: channels[name] for name in channel_names},
        "candidate_union": [{"retrieved_by": ["exact", "normalized"]}],
        "standardized_candidates": [{"synthetic": True}],
        "constraints": {"standard_only": False},
        "warnings": ["synthetic warning"],
    }
    original = deepcopy(full_result)
    service = StubMappingService()
    service.async_concept_candidate_bundle = AsyncMock(return_value=full_result)
    server = build_server(service)
    captured = {}
    monkeypatch.setattr(FastMCP, "run", lambda app, **kwargs: captured.update(app=app))
    server.run()

    async def run():
        async with create_connected_server_and_client_session(
            captured["app"]
        ) as client:
            result = await client.call_tool(
                "concept_candidate_bundle",
                {"query": "demo", **CANDIDATE_OPTIONAL_ARGS},
            )
            assert not result.isError
            assert json.loads(result.content[0].text) == result.structuredContent
            return result.structuredContent

    result = asyncio.run(run())
    expected = {
        **original,
        "channels": {
            name: {"available": channel["available"], "count": len(channel["results"])}
            for name, channel in original["channels"].items()
            if name != "embedding"
        },
    }
    if "embedding" in channel_names:
        expected["channels"]["embedding"] = {
            "available": False,
            "requested": 5,
            "returned": 0,
            "dropped_not_in_vocabulary": 3,
        }
    assert result.pop("effective_params")["active_only"] is True
    assert result == expected
    assert full_result == original
    service.async_concept_candidate_bundle.assert_awaited_once()
    forwarded = service.async_concept_candidate_bundle.await_args.kwargs
    assert forwarded["domain"] == CANDIDATE_OPTIONAL_ARGS["domain_id"]
    assert {
        name: forwarded[name] for name in CANDIDATE_OPTIONAL_ARGS if name != "domain_id"
    } == {
        name: value
        for name, value in CANDIDATE_OPTIONAL_ARGS.items()
        if name != "domain_id"
    }


def test_concept_search_normalized_passes_bounded_limit_to_service():
    service = StubMappingService()
    server = build_server(service)

    result = server.call("concept_search_normalized", query=" Diabetes ", limit=50)

    assert result["normalized_query"] == "demo"
    assert service.calls == [
        (
            "concept_search_normalized",
            {
                "query": " Diabetes ",
                "domain": None,
                "vocabulary_id": None,
                "parent_ids": None,
                "standard_only": False,
                "active_only": True,
                "include_synonyms": False,
                "normalization_profile": "verbatim",
                "remove_stop_phrases": True,
                "limit": 50,
                "allow_unindexed_scan": False,
            },
        )
    ]


def test_concept_search_normalized_forwards_parent_scope():
    service = StubMappingService()
    server = build_server(service)

    server.call("concept_search_normalized", query="Diabetes", parent_ids=[101])

    assert service.calls[0][1]["parent_ids"] == [101]


def test_concept_candidate_bundle_rejects_invalid_input_from_service():
    class InvalidService(StubMappingService):
        async def async_concept_candidate_bundle(self, query: str, **kwargs):
            raise ValueError("query must be a non-empty string")

    server = build_server(InvalidService())

    result = server.call("concept_candidate_bundle", query="   ")

    assert result == {
        "error": True,
        "code": "INVALID_INPUT",
        "message": "query must be non-empty.",
        "target": "query",
        "hint": "Check the tool's argument names and bounds.",
        "retryable": False,
    }


def test_concept_nearest_standard_ancestor_returns_groundworkers_error_dict():
    class ErrorService(StubMappingService):
        async def async_concept_nearest_standard_ancestor(self, **kwargs):
            raise GroundworkersError("NOT_FOUND", "missing")

    server = build_server(ErrorService())

    result = server.call("concept_nearest_standard_ancestor", concept_id=999)

    assert result == {
        "error": True,
        "code": "NOT_FOUND",
        "message": "missing",
        "target": "concept_id",
        "hint": None,
        "retryable": False,
    }


def test_concept_mapping_context_separates_ancestor_depth_from_limit():
    service = StubMappingService()
    server = build_server(service)

    server.call(
        "concept_mapping_context",
        concept_id=123,
        ancestor_limit=50,
        ancestor_max_depth=0,
        descendant_limit=5,
        neighbor_limit=50,
        embedding_neighbor_limit=5,
    )

    assert service.calls == [
        (
            "concept_mapping_context",
            {
                "concept_id": 123,
                "include_standard_mapping": True,
                "include_ancestors": True,
                "include_descendants": False,
                "include_relationship_summary": True,
                "include_neighbors": True,
                "include_embedding_neighbors": False,
                "ancestor_limit": 50,
                "ancestor_max_depth": 0,
                "descendant_limit": 5,
                "neighbor_limit": 50,
                "embedding_neighbor_limit": 5,
            },
        )
    ]


@pytest.mark.parametrize(
    ("tool_name", "parameter", "minimum", "maximum", "default"),
    [
        ("concept_search_fulltext", "limit", 1, 30, 25),
        ("concept_mapping_context", "descendant_limit", 1, 10, 10),
        ("concept_mapping_context", "neighbor_limit", 1, 100, 15),
        ("concept_mapping_context", "embedding_neighbor_limit", 1, 20, 10),
    ],
)
def test_tool_parameter_bounds_are_advertised_and_enforced_over_mcp(
    monkeypatch, tool_name, parameter, minimum, maximum, default
):
    mapping_service = StubMappingService()
    server = build_server(mapping_service)
    vocab_service = Mock()
    vocab_service.search_fulltext.return_value = ([], True)
    register_search_tools(server, vocab_service)
    captured = {}
    monkeypatch.setattr(FastMCP, "run", lambda app, **kwargs: captured.update(app=app))
    server.run()

    async def exercise_client():
        async with create_connected_server_and_client_session(
            captured["app"]
        ) as client:
            tools = (await client.list_tools()).tools
            tool = next(item for item in tools if item.name == tool_name)
            schema = tool.inputSchema["properties"][parameter]
            assert schema["minimum"] == minimum
            assert schema["maximum"] == maximum
            assert schema["default"] == default

            base_arguments = (
                {"query": "diabetes"}
                if tool_name == "concept_search_fulltext"
                else {"concept_id": 123}
            )
            for value in (minimum, maximum):
                result = await client.call_tool(
                    tool_name, {**base_arguments, parameter: value}
                )
                assert not result.isError
                if tool_name == "concept_search_fulltext":
                    assert (
                        vocab_service.search_fulltext.call_args.kwargs["limit"]
                        == value + 1
                    )
                else:
                    assert mapping_service.calls[-1][1][parameter] == value

            result = await client.call_tool(tool_name, base_arguments)
            assert not result.isError
            if tool_name == "concept_search_fulltext":
                assert (
                    vocab_service.search_fulltext.call_args.kwargs["limit"]
                    == default + 1
                )
            else:
                assert mapping_service.calls[-1][1][parameter] == default

            for value in (0, maximum + 1):
                mapping_calls_before = len(mapping_service.calls)
                search_calls_before = vocab_service.search_fulltext.call_count
                result = await client.call_tool(
                    tool_name, {**base_arguments, parameter: value}
                )
                assert result.isError
                assert len(mapping_service.calls) == mapping_calls_before
                assert vocab_service.search_fulltext.call_count == search_calls_before

    asyncio.run(exercise_client())


def test_mapping_evaluate_candidates_calls_service():
    service = StubMappingService()
    server = build_server(service)

    result = server.call(
        "mapping_evaluate_candidates", predicted_mappings=[], reference_mappings=[]
    )

    assert result["summary_metrics"]["accuracy"] == 1.0
    assert service.calls[0][0] == "mapping_evaluate_candidates"


def test_concept_mapping_context_size_limit_trims_neighbors_before_hierarchy():
    def rows(start, count):
        return [
            {"concept_id": start + index, "concept_name": "é" * 500}
            for index in range(count)
        ]

    context = {
        "concept": {"concept_id": 123},
        "ancestors": rows(1000, 10),
        "ancestor_scope": {"limit": 10, "total": 10, "truncated": False},
        "neighbors": rows(2000, 100),
        "embedding_neighbors": rows(3000, 20),
    }
    service = StubMappingService()
    service.concept_mapping_context = Mock(return_value=context)

    result = build_server(service).call("concept_mapping_context", concept_id=123)

    assert len(to_json(result, fallback=str, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES
    assert result["size_limited"] is True
    assert result["truncation"]["reason"] == "response_size"
    assert result["ancestors"] == context["ancestors"]
    assert result["ancestor_scope"]["truncated"] is False
    assert result["embedding_neighbors"] == context["embedding_neighbors"]
    kept = len(result["neighbors"])
    assert 0 < kept < 100
    assert result["neighbors"] == context["neighbors"][:kept]
    assert result["warnings"] == [
        f"Response cut to fit {TOOL_RESPONSE_BUDGET_BYTES // 1024} KB: "
        f"neighbors kept {kept} of 100. "
        "Lower the limits or leave out sections."
    ]


def test_concept_mapping_context_within_budget_is_unchanged_apart_from_flag():
    service = StubMappingService()

    result = build_server(service).call("concept_mapping_context", concept_id=123)

    assert result == {
        "status": "ok",
        "concept": {"concept_id": 123},
        "size_limited": False,
    }


def test_expression_truncates_aggregate_rows_without_losing_input_outcomes():
    service = StubMappingService()
    rows = [{"concept_id": i, "concept_name": "é" * 300} for i in range(1, 200)]
    service.concept_resolve_mapping_expression = Mock(
        return_value={
            "status": "partial",
            "expression_items": [
                {"concept_id": 1, "status": "ok"},
                {"concept_id": 999, "status": "error", "error": {"code": "NOT_FOUND"}},
            ],
            "resolved_concept_ids": [row["concept_id"] for row in rows],
            "resolved_concepts": rows,
            "excluded_concepts": [],
            "counts": {"resolved": len(rows), "excluded": 0},
        }
    )
    reply = build_server(service).call(
        "concept_resolve_mapping_expression",
        items=[{"concept_id": 1}, {"concept_id": 999}],
    )

    assert reply["status"] == "partial"
    assert [item["status"] for item in reply["expression_items"]] == ["ok", "error"]
    assert reply["counts"]["resolved"] == len(rows)
    assert 0 < len(reply["resolved_concepts"]) < len(rows)
    assert reply["truncation"]["reason"] == "response_size"
    assert len(to_json(reply, indent=2)) <= TOOL_RESPONSE_BUDGET_BYTES
    assert reply["resolved_concept_ids"] == [
        row["concept_id"] for row in reply["resolved_concepts"]
    ]


def test_expression_marks_truncation_when_the_database_total_exceeds_the_rows():
    service = StubMappingService()
    service.concept_resolve_mapping_expression = Mock(
        return_value={
            "status": "ok",
            "expression_items": [{"concept_id": 1, "status": "ok"}],
            "resolved_concept_ids": [1, 2],
            "resolved_concepts": [{"concept_id": 1}, {"concept_id": 2}],
            "excluded_concepts": [],
            "counts": {"resolved": 198029, "excluded": 0},
        }
    )
    reply = build_server(service).call(
        "concept_resolve_mapping_expression", items=[{"concept_id": 1}]
    )

    assert reply["resolved_concept_ids"] == [1, 2]
    assert reply["truncation"]["returned"] == 2
    assert reply["truncation"]["total"] == 198029
    assert reply["truncation"]["reason"] == "limit"


def test_shared_ancestor_error_targets_the_invalid_constraint():
    from groundworkers.base.ancestry import SharedAncestorRequest

    service = StubMappingService()

    def build(concept_ids, **kwargs):
        SharedAncestorRequest(concept_ids=concept_ids, **kwargs)
        raise AssertionError("request should be invalid")

    service.concept_shared_standard_ancestor = build
    result = build_server(service).call(
        "concept_shared_standard_ancestor",
        concept_ids=[1, 2],
        vocabulary_ids=["  "],
    )
    assert result["code"] == "INVALID_INPUT"
    assert result["target"] == "vocabulary_ids"
