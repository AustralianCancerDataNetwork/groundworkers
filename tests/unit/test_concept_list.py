from __future__ import annotations

import asyncio
import json

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent
from sqlalchemy import create_engine, text

from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.base.results import TOOL_RESPONSE_BUDGET_BYTES, fits_tool_budget
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.vocab import VocabService
from groundworkers.tools.concept_tools import register_concept_list_tool
from tests.support.omop import route_sqlite_omop_roles

_DDL = (
    """
    CREATE TABLE concept (
        concept_id INTEGER PRIMARY KEY,
        concept_name VARCHAR NOT NULL,
        domain_id VARCHAR NOT NULL,
        vocabulary_id VARCHAR NOT NULL,
        concept_class_id VARCHAR NOT NULL,
        standard_concept VARCHAR,
        concept_code VARCHAR NOT NULL,
        valid_start_date DATE NOT NULL,
        valid_end_date DATE NOT NULL,
        invalid_reason VARCHAR
    )
    """,
    """
    CREATE TABLE domain (
        domain_id VARCHAR PRIMARY KEY,
        domain_name VARCHAR NOT NULL,
        domain_concept_id INTEGER NOT NULL
    )
    """,
)
_DOMAINS = ("Condition", "Drug", "Measurement", "Meas Value", "Observation")
# (concept_id, vocabulary_id, domain_id, concept_class_id, standard_concept, invalid_reason)
_SMALL = (
    (1, "SNOMED", "Condition", "Clinical Finding", "S", None),
    (2, "SNOMED", "Condition", "Clinical Finding", "S", "D"),
    (3, "SNOMED", "Measurement", "Observable Entity", "S", None),
    (4, "ICD10CM", "Condition", "3-char nonbill code", None, None),
    (5, "ICD10CM", "Condition", "4-char billing code", None, "U"),
    (6, "ATC", "Drug", "ATC 1st", "C", None),
    (7, "CAP", "Observation", "CAP Header", None, None),
    (8, "CAP", "Observation", "CAP Header", " ", None),
    (9, "CAP", "Meas Value", "CAP Value", "S", " "),
)
_PAGE_IDS = tuple(range(1_000, 1_023))
_BULK_IDS = tuple(range(10_000, 10_400))


def _row(concept_id, vocabulary_id, domain_id, class_id, standard, invalid, name=None):
    return {
        "concept_id": concept_id,
        "concept_name": name or f"Concept {concept_id}",
        "domain_id": domain_id,
        "vocabulary_id": vocabulary_id,
        "concept_class_id": class_id,
        "standard_concept": standard,
        "concept_code": f"C{concept_id}",
        "valid_start_date": "2000-01-01",
        "valid_end_date": "2099-12-31",
        "invalid_reason": invalid,
    }


def _rows():
    rows = [_row(*spec) for spec in _SMALL]
    rows += [_row(i, "PAGE", "Observation", "Answer", None, None) for i in _PAGE_IDS]
    rows += [
        _row(i, "BULK", "Observation", "Answer", None, None, name=f"{i} " + "x" * 200)
        for i in _BULK_IDS
    ]
    return rows


@pytest.fixture(scope="module", params=["sqlite", "duckdb"])
def vocab_service(request, tmp_path_factory):
    path = tmp_path_factory.mktemp(request.param) / "vocabulary.db"
    engine = route_sqlite_omop_roles(create_engine(f"{request.param}:///{path}"))
    insert = text(
        "INSERT INTO concept VALUES (:concept_id, :concept_name, :domain_id, "
        ":vocabulary_id, :concept_class_id, :standard_concept, :concept_code, "
        "CAST(:valid_start_date AS DATE), CAST(:valid_end_date AS DATE), :invalid_reason)"
    )
    with engine.begin() as connection:
        for ddl in _DDL:
            connection.execute(text(ddl))
        connection.execute(
            text("INSERT INTO domain VALUES (:domain_id, :domain_id, :n)"),
            [{"domain_id": d, "n": n} for n, d in enumerate(_DOMAINS, 1)],
        )
        connection.execute(insert, _rows())
    yield VocabService(CDMAdapter(engine))
    engine.dispose()


@pytest.fixture(scope="module")
def server(vocab_service):
    server = GroundworkersMCPServer("concept-list-test")
    register_concept_list_tool(server, vocab_service)
    return server


def _ids(result):
    return [row["concept_id"] for row in result["concepts"]]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"vocabulary_ids": ["SNOMED"]}, [1, 3]),
        ({"vocabulary_ids": ["SNOMED", "ICD10CM"]}, [1, 3, 4]),
        ({"domain_ids": ["Condition"]}, [1, 4]),
        ({"domain_ids": ["Condition", "Drug"]}, [1, 4, 6]),
        ({"concept_class_ids": ["Clinical Finding"]}, [1]),
        ({"concept_class_ids": ["Clinical Finding", "ATC 1st"]}, [1, 6]),
        ({"vocabulary_ids": ["SNOMED", "ICD10CM"], "domain_ids": ["Condition"]}, [1, 4]),
        (
            {
                "vocabulary_ids": ["SNOMED", "ICD10CM"],
                "domain_ids": ["Condition"],
                "concept_class_ids": ["3-char nonbill code"],
            },
            [4],
        ),
    ],
)
def test_filters_alone_and_combined(server, filters, expected):
    result = server.call("concept_list", **filters)

    assert _ids(result) == expected
    assert result["total"] == len(expected)
    for name in ("vocabulary_ids", "domain_ids", "concept_class_ids"):
        assert result[name] == filters.get(name)


@pytest.mark.parametrize(
    ("standard_concept", "expected"),
    [
        ("any", [1, 3, 4, 6, 7, 8, 9]),
        ("S", [1, 3, 9]),
        ("C", [6]),
        ("non_standard", [4, 7, 8]),
    ],
)
def test_standard_concept_selection(server, standard_concept, expected):
    result = server.call(
        "concept_list",
        vocabulary_ids=["SNOMED", "ICD10CM", "ATC", "CAP"],
        standard_concept=standard_concept,
    )

    assert _ids(result) == expected
    assert result["standard_concept"] == standard_concept


def test_active_only_keeps_or_drops_invalid_concepts(server):
    active = server.call("concept_list", vocabulary_ids=["SNOMED", "ICD10CM"])
    every = server.call(
        "concept_list", vocabulary_ids=["SNOMED", "ICD10CM"], active_only=False
    )

    assert _ids(active) == [1, 3, 4]
    assert active["active_only"] is True
    assert _ids(every) == [1, 2, 3, 4, 5]
    assert {row["concept_id"]: row["invalid_reason"] for row in every["concepts"]} == {
        1: None,
        2: "D",
        3: None,
        4: None,
        5: "U",
    }


def test_rows_carry_the_listing_columns_with_blank_flags_as_null(server):
    result = server.call("concept_list", vocabulary_ids=["CAP"])

    assert result["concepts"] == [
        {
            "concept_id": 7,
            "concept_name": "Concept 7",
            "domain_id": "Observation",
            "vocabulary_id": "CAP",
            "concept_class_id": "CAP Header",
            "standard_concept": None,
            "concept_code": "C7",
            "invalid_reason": None,
        },
        {
            "concept_id": 8,
            "concept_name": "Concept 8",
            "domain_id": "Observation",
            "vocabulary_id": "CAP",
            "concept_class_id": "CAP Header",
            "standard_concept": None,
            "concept_code": "C8",
            "invalid_reason": None,
        },
        {
            "concept_id": 9,
            "concept_name": "Concept 9",
            "domain_id": "Meas Value",
            "vocabulary_id": "CAP",
            "concept_class_id": "CAP Value",
            "standard_concept": "S",
            "concept_code": "C9",
            "invalid_reason": None,
        },
    ]


def test_domains_are_canonicalised_and_echoed(server):
    result = server.call("concept_list", domain_ids=["meas value"])

    assert _ids(result) == [9]
    assert result["domain_ids"] == ["Meas Value"]


def test_unknown_domain_is_invalid_input(server):
    result = server.call("concept_list", domain_ids=["Nonsense"])

    assert (result["error"], result["code"]) == (True, "INVALID_INPUT")
    assert "Nonsense" in result["message"]


def test_unknown_vocabulary_returns_an_empty_page(server):
    result = server.call("concept_list", vocabulary_ids=["No such vocabulary"])

    assert result["concepts"] == []
    assert (result["total"], result["returned"]) == (0, 0)
    assert (result["truncated"], result["next_offset"]) == (False, None)


def test_call_without_a_column_filter_is_refused(server):
    result = server.call("concept_list", standard_concept="S", active_only=False)

    assert (result["error"], result["code"]) == (True, "INVALID_INPUT")
    assert "vocabulary_ids" in result["message"]


def test_pages_are_disjoint_and_concatenate_to_one_page(server):
    whole = server.call("concept_list", vocabulary_ids=["PAGE"], limit=500)
    pages, offset = [], 0
    while offset is not None:
        page = server.call("concept_list", vocabulary_ids=["PAGE"], limit=5, offset=offset)
        pages.append(page)
        offset = page["next_offset"]

    assert _ids(whole) == list(_PAGE_IDS)
    assert whole["next_offset"] is None and whole["truncated"] is False
    assert [page["returned"] for page in pages] == [5, 5, 5, 5, 3]
    assert {page["total"] for page in pages} == {len(_PAGE_IDS)}
    assert [page["offset"] for page in pages] == [0, 5, 10, 15, 20]
    assert all(page["truncated"] for page in pages[:-1])
    assert pages[-1]["truncated"] is False
    listed = [concept_id for page in pages for concept_id in _ids(page)]
    assert listed == _ids(whole)
    assert len(set(listed)) == len(listed)
    assert all(page["size_limited"] is False for page in pages)


def test_offset_past_the_end_returns_an_empty_last_page(server):
    result = server.call("concept_list", vocabulary_ids=["PAGE"], offset=100)

    assert result["concepts"] == []
    assert result["total"] == len(_PAGE_IDS)
    assert result["next_offset"] is None


def test_large_page_is_trimmed_to_the_response_budget_and_resumes(server):
    first = server.call("concept_list", vocabulary_ids=["BULK"], limit=500)

    assert fits_tool_budget(first)
    assert first["size_limited"] is True
    assert first["truncated"] is True
    assert 0 < first["returned"] < len(_BULK_IDS)
    assert first["next_offset"] == first["returned"]
    assert first["total"] == len(_BULK_IDS)

    listed, page = _ids(first), first
    while page["next_offset"] is not None:
        page = server.call(
            "concept_list", vocabulary_ids=["BULK"], limit=500, offset=page["next_offset"]
        )
        assert fits_tool_budget(page)
        listed += _ids(page)

    assert listed == list(_BULK_IDS)


def _run_mcp(server, check):
    captured: list[FastMCP] = []
    original = FastMCP.run
    FastMCP.run = lambda app, **kwargs: captured.append(app)
    try:
        server.run()
    finally:
        FastMCP.run = original

    async def run():
        async with create_connected_server_and_client_session(captured[0]) as client:
            await check(client)

    asyncio.run(run())


def test_schema_rejects_invalid_arguments(server):
    async def check(client):
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        schema = tools["concept_list"].inputSchema["properties"]
        assert (schema["limit"]["minimum"], schema["limit"]["maximum"]) == (1, 500)
        assert schema["limit"]["default"] == 100
        assert schema["offset"]["minimum"] == 0
        assert schema["standard_concept"]["enum"] == ["S", "C", "non_standard", "any"]
        for args in (
            {"vocabulary_ids": []},
            {"domain_ids": []},
            {"concept_class_ids": []},
            {"vocabulary_ids": [""]},
            {"vocabulary_ids": ["V"] * 21},
            {"vocabulary_ids": ["SNOMED"], "offset": -1},
            {"vocabulary_ids": ["SNOMED"], "limit": 0},
            {"vocabulary_ids": ["SNOMED"], "limit": 501},
            {"vocabulary_ids": ["SNOMED"], "standard_concept": "N"},
        ):
            result = await client.call_tool("concept_list", args)
            assert result.isError, args

    _run_mcp(server, check)


def test_mcp_reply_is_structured_and_fits_the_budget(server):
    async def check(client):
        result = await client.call_tool(
            "concept_list", {"vocabulary_ids": ["BULK"], "limit": 500}
        )
        assert result.isError is False
        (content,) = result.content
        assert isinstance(content, TextContent)
        assert len(content.text.encode("utf-8")) <= TOOL_RESPONSE_BUDGET_BYTES
        assert result.structuredContent == json.loads(content.text)
        assert result.structuredContent["size_limited"] is True

    _run_mcp(server, check)
