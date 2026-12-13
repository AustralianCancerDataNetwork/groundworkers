from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from groundworkers.base.ancestry import PositiveConceptId
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import ResultLimit
from groundworkers.base.replies import (
    ToolReply,
    describe_truncation,
    fit_batch_reply,
    fit_search_reply,
)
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


class NavigateToStandardItem(BaseModel):
    source_concept_id: PositiveConceptId
    source_concept_name: str | None = None
    source_standard_concept: bool | None = None
    source_classification_concept: bool | None = None
    standard_concepts: list[dict[str, Any]]
    status: Literal["ok", "no_match", "error"]
    error: dict[str, Any] | None = None


class NavigateToStandardReply(ToolReply):
    item_fields = ("results",)

    results: list[NavigateToStandardItem]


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
        effect_class="read",
        result_model=NavigateToStandardReply,
    )
    def concept_navigate_to_standard(
        concept_ids: Annotated[
            list[PositiveConceptId],
            Field(min_length=1, max_length=100, description="Up to 100 concept IDs."),
        ],
    ) -> dict[str, Any]:
        """Resolve known concept IDs to standard targets via Maps to, in input order.

        A standard concept returns itself. Check each item's status. When cut to fit, see truncation.
        """
        try:
            mappings = {
                m.source_concept_id: serialise_standard_mapping(m)
                for m in vocab_service.navigate_to_standard(concept_ids)
            }
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code, exc.message, target="concept_ids", hint=exc.hint
            ) from exc
        results = []
        for index, cid in enumerate(concept_ids):
            mapped = mappings.get(cid)
            if mapped is None:
                error = GroundworkersError(
                    "NOT_FOUND",
                    f"Concept {cid} was not found.",
                    target=f"concept_ids.{index}",
                    hint="Use a concept ID from the loaded vocabulary.",
                )
                results.append(
                    {
                        "source_concept_id": cid,
                        "standard_concepts": [],
                        "status": "error",
                        "error": error.to_dict(),
                    }
                )
            else:
                results.append(
                    {
                        **mapped,
                        "status": "ok" if mapped["standard_concepts"] else "no_match",
                    }
                )
        results = [
            NavigateToStandardItem.model_validate(item).model_dump(mode="json")
            for item in results
        ]
        return fit_batch_reply({"status": "ok", "results": results}, "results")
