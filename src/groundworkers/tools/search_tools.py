from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import ResultLimit
from groundworkers.base.replies import ToolReply, describe_truncation, fit_search_reply
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.mapping import map_search_results
from groundworkers.services.vocab import (
    ConceptMatch,
    VocabService,
    serialise_concept_match,
    serialise_standard_mapping,
)
from groundworkers.toolsets import Toolset


class ExactSearchReply(ToolReply):
    query: str
    results: list[dict[str, Any]]


class FullTextSearchReply(ExactSearchReply):
    tsvector_available: bool


def _lexical_reply(
    vocab: VocabService,
    matches: list[ConceptMatch],
    query: str,
    *,
    channel: str,
    domain_id: str | None,
    standard_only: bool,
    active_only: bool,
    limit: int,
) -> dict[str, Any]:
    rows = [serialise_concept_match(match) for match in matches]
    warning = None
    if standard_only:
        rows, warning = map_search_results(
            vocab,
            rows,
            channel=channel,
            domain=domain_id,
            active_only=active_only,
        )
    reply: dict[str, Any] = {
        "query": query.strip(),
        "status": "ok" if rows else "no_match",
        "results": rows[:limit],
    }
    if warning:
        reply["warnings"] = [warning]
    if truncation := describe_truncation(
        "limit", returned=len(reply["results"]), total=len(rows)
    ):
        reply["truncation"] = truncation.model_dump(exclude_none=True)
    return reply


def register_search_tools(
    server: GroundworkersMCPServer, vocab_service: VocabService
) -> None:
    """Register lexical search tools against the MCP server."""

    @server.tool(
        "concept_search_exact",
        toolsets=(Toolset.SEARCH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=ExactSearchReply,
    )
    def concept_search_exact(
        query: Annotated[str, Field(description="Exact name or synonym to match.")],
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Exact vocabulary_id filter.")
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Replace non-standard hits with Maps to targets.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
        include_synonyms: Annotated[
            bool, Field(description="Also match synonyms.")
        ] = True,
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 25,
    ) -> dict[str, Any]:
        """Confirm an exact name or synonym.

        An exact hit shows the label exists. Check the candidate bundle for competing meanings of short terms and abbreviations.
        Case-insensitive. Up to 50 results. If cut to fit, see truncation.
        With standard_only, vocabulary_id filters sources before mapping."""
        if not query.strip():
            raise GroundworkersError(
                "INVALID_INPUT", "query must be non-empty.", target="query"
            )
        results = vocab_service.search_exact(
            query,
            domain=domain_id,
            vocabulary_id=vocabulary_id,
            active_only=active_only,
            include_synonyms=include_synonyms,
            limit=limit + 1,
        )
        response = _lexical_reply(
            vocab_service,
            results,
            query,
            channel="exact",
            domain_id=domain_id,
            standard_only=standard_only,
            active_only=active_only,
            limit=limit,
        )
        return fit_search_reply(response, "results")

    @server.tool(
        "concept_search_fulltext",
        toolsets=(Toolset.SEARCH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=FullTextSearchReply,
    )
    def concept_search_fulltext(
        query: Annotated[str, Field(description="Words to search for.")],
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Exact vocabulary_id filter.")
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Replace non-standard hits with Maps to targets.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
        include_synonyms: Annotated[
            bool, Field(description="Also search synonyms.")
        ] = True,
        min_rank: Annotated[
            float, Field(ge=0, le=1, description="Minimum ts_rank.")
        ] = 0.0,
        limit: Annotated[int, Field(ge=1, le=30, description="Maximum results.")] = 25,
    ) -> dict[str, Any]:
        """Find ranked word matches when exact search is too narrow.

        PostgreSQL only. Up to 30 results. If cut to fit, see truncation.
        With standard_only, vocabulary_id filters sources before mapping."""
        if not query.strip():
            raise GroundworkersError(
                "INVALID_INPUT", "query must be non-empty.", target="query"
            )
        canonical_domain = (
            vocab_service.resolve_domain(domain_id) if domain_id is not None else None
        )
        results, fts_available = vocab_service.search_fulltext(
            query,
            domain=canonical_domain,
            vocabulary_id=vocabulary_id,
            active_only=active_only,
            include_synonyms=include_synonyms,
            min_rank=min_rank,
            limit=limit + 1,
        )
        response = _lexical_reply(
            vocab_service,
            results,
            query,
            channel="fulltext",
            domain_id=canonical_domain,
            standard_only=standard_only,
            active_only=active_only,
            limit=limit,
        )
        response["tsvector_available"] = fts_available
        return fit_search_reply(response, "results")

    @server.tool(
        "concept_navigate_to_standard",
        toolsets=(Toolset.MAPPING,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_navigate_to_standard(
        concept_ids: Annotated[
            list[int], Field(description="List of concept_ids to resolve.")
        ],
    ) -> dict[str, Any]:
        """Resolve concept_ids (for example non-standard search hits) to their standard equivalents
        via Maps to, in one call. Standard concepts return themselves; unmapped concepts return
        []; unknown ids are omitted."""
        if not concept_ids:
            return {"results": []}
        if len(concept_ids) > 100:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_ids must contain at most 100 entries",
            }
        if any(not 1 <= cid <= MAX_OMOP_CONCEPT_ID for cid in concept_ids):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "all concept_ids must be positive integers",
            }
        try:
            mappings = vocab_service.navigate_to_standard(concept_ids)
            return {"results": [serialise_standard_mapping(m) for m in mappings]}
        except GroundworkersError as exc:
            return exc.to_dict()
