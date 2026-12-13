from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from groundworkers.adapters.omop_emb import CandidateSearchLimits, OmopEmbAdapter
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import ResultLimit
from groundworkers.base.replies import ToolReply, fit_search_reply
from groundworkers.base.results import embedding_result_count
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.base.workers import run_blocking, run_in_worker
from groundworkers.services.mapping import (
    EMBEDDING_CANDIDATE_WINDOW,
    postfilter_standard_candidates,
)
from groundworkers.services.vocab import VocabService
from groundworkers.toolsets import Toolset


class EmbeddingSearchReply(ToolReply):
    query_text: str
    model_name: str
    results: list[dict[str, Any]]
    requested: int
    returned: int
    dropped_not_in_vocabulary: int


class EmbeddingBatchItem(BaseModel):
    status: Literal["ok", "no_match", "error"]
    results: list[dict[str, Any]]
    requested: int
    returned: int
    dropped_not_in_vocabulary: int = 0
    error: dict[str, Any] | None = None


class EmbeddingBatchReply(ToolReply):
    query_texts: list[str]
    model_name: str
    results: list[EmbeddingBatchItem]


class _SearchOptions(TypedDict):
    limit: int
    domain: str | None
    vocabulary: str | None
    active_only: bool


class _SingleSearchOptions(_SearchOptions):
    query: str


class _BatchSearchOptions(_SearchOptions):
    queries: list[str]
    batch_size: int


async def _search_embedding_candidates(
    search: Callable[..., Awaitable[dict[str, Any]]],
    vocab: VocabService | None,
    *,
    limit: int,
    domain: str | None,
    vocabulary: str | None,
    active_only: bool,
    **kwargs: Any,
) -> dict[str, Any]:
    if vocab is None:
        raise GroundworkersError(
            "BACKEND_UNAVAIL",
            "The vocabulary service is required for standard-only embedding search.",
        )
    result = await search(
        limit=CandidateSearchLimits(max(limit, EMBEDDING_CANDIDATE_WINDOW), limit),
        domain=domain,
        vocabulary=vocabulary,
        standard_only=True,
        active_only=active_only,
        **kwargs,
    )
    batch = "queries" in kwargs
    rows_by_query = result["results"] if batch else [result["results"]]
    groups, _ = await run_in_worker(
        postfilter_standard_candidates,
        vocab,
        [("embedding", rows) for rows in rows_by_query],
        domain=domain,
        active_only=active_only,
    )
    if batch:
        result["results"] = [rows[:limit] for rows, _ in groups]
        result["warnings"] = [
            f"query {index} ({query!r}): {warning}"
            for index, (query, (_, warning)) in enumerate(
                zip(kwargs["queries"], groups, strict=True), start=1
            )
            if warning
        ]
    else:
        ((rows, warning),) = groups
        result["results"] = rows[:limit]
        if warning:
            result.setdefault("warnings", []).append(warning)
    return result


async def _embedding_domain(
    vocab: VocabService | None, domain_id: str | None
) -> str | None:
    if domain_id is None:
        return None
    if vocab is None:
        raise GroundworkersError(
            "BACKEND_UNAVAIL",
            "The vocabulary service is required to validate the domain.",
            target="domain_id",
        )
    return await run_blocking(vocab.resolve_domain, domain_id)


def register_embedding_resources(
    server: GroundworkersMCPServer, emb_adapter: OmopEmbAdapter
) -> None:
    @server.resource(
        "embedding://models",
        description=(
            "List all locally available embedding models with their backend type, "
            "provider, dimensions, and indexed concept count."
        ),
    )
    def embedding_models() -> str:
        status = emb_adapter.index_status()
        return json.dumps(
            {
                "backend_type": status.get("backend_type"),
                "available": status.get("available", False),
                "models": status.get("models", []),
            }
        )


def register_embedding_tools(
    server: GroundworkersMCPServer,
    emb_adapter: OmopEmbAdapter,
    vocab: VocabService | None,
) -> None:
    @server.tool(
        "embedding_index_status",
        toolsets=(Toolset.EMBEDDING,),
        required_backends=("omop_emb",),
        cost_class="point",
        data_class="vocabulary",
    )
    def embedding_index_status() -> dict[str, Any]:
        """Returns status of the embedding backend and registered models."""
        try:
            return emb_adapter.index_status()
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "embedding_neighbours",
        toolsets=(Toolset.EMBEDDING,),
        required_backends=("omop_emb",),
        cost_class="scan",
        data_class="vocabulary",
    )
    def embedding_neighbours(
        concept_id: int,
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 10,
        standard_only: bool = True,
        active_only: bool = True,
    ) -> dict[str, Any]:
        """Returns nearest embedding-space neighbours for one OMOP concept.

        The default uses the partial vector index on is_standard AND is_valid. Pass
        standard_only=False to include non-standard neighbours, at the cost of a full scan.
        """
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            return emb_adapter.get_neighbours(
                concept_id=concept_id,
                limit=limit,
                standard_only=standard_only,
                active_only=active_only,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "embedding_search",
        toolsets=(
            Toolset.EMBEDDING,
            Toolset.SEARCH,
        ),
        required_backends=("omop_emb",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=EmbeddingSearchReply,
    )
    async def embedding_search(
        query: Annotated[str, Field(description="Text to search for by meaning.")],
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 25,
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Filter by vocabulary ID.")
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Replace non-standard hits with Maps to targets.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
    ) -> dict[str, Any]:
        """Search by meaning when lexical search misses a paraphrase or misspelling.

        Verify candidates with concept_get. Up to 50 results. If cut to fit, see truncation.
        Compare returned with requested before treating a short list as evidence that nothing fits.
        With standard_only, vocabulary_id filters sources before mapping."""
        if not query.strip():
            raise GroundworkersError(
                "INVALID_INPUT", "query must be non-empty.", target="query"
            )
        options = _SingleSearchOptions(
            query=query,
            limit=limit,
            domain=await _embedding_domain(vocab, domain_id),
            vocabulary=vocabulary_id,
            active_only=active_only,
        )
        try:
            if standard_only:
                result = await _search_embedding_candidates(
                    emb_adapter.async_search, vocab, **options
                )
            else:
                result = await emb_adapter.async_search(standard_only=False, **options)
        except NotImplementedError as exc:
            raise GroundworkersError("BACKEND_UNAVAIL", str(exc)) from exc
        result.update(
            embedding_result_count(
                limit,
                len(result["results"]),
                result.setdefault("warnings", []),
                dropped_not_in_vocabulary=result.pop("dropped_not_in_vocabulary", 0),
            )
        )
        result["status"] = "ok" if result["results"] else "no_match"
        return fit_search_reply(result, "results")

    @server.tool(
        "embedding_search_batch",
        toolsets=(
            Toolset.EMBEDDING,
            Toolset.SEARCH,
        ),
        required_backends=("omop_emb",),
        cost_class="neighbourhood",
        data_class="vocabulary",
        result_model=EmbeddingBatchReply,
    )
    async def embedding_search_batch(
        queries: Annotated[
            list[str],
            Field(min_length=1, max_length=256, description="Texts to search."),
        ],
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 25,
        domain_id: Annotated[
            str | None, Field(description="Filter by domain ID.")
        ] = None,
        vocabulary_id: Annotated[
            str | None, Field(description="Filter by vocabulary ID.")
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Replace hits with Maps to targets.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
        batch_size: Annotated[
            int, Field(ge=1, le=128, description="Provider batch size.")
        ] = 32,
    ) -> dict[str, Any]:
        """Use one semantic search call for multiple texts with shared filters.

        Up to 256 queries and 50 hits each. Each item has a status. If cut to fit, see truncation.
        For each query, compare returned with requested before treating a short list as evidence that nothing fits.
        With standard_only, vocabulary_id filters sources before mapping.
        """
        valid_queries = [query for query in queries if query.strip()]
        if not valid_queries:
            raise GroundworkersError(
                "INVALID_INPUT",
                "queries must contain searchable text.",
                target="queries",
            )
        options = _BatchSearchOptions(
            queries=valid_queries,
            limit=limit,
            domain=await _embedding_domain(vocab, domain_id),
            vocabulary=vocabulary_id,
            active_only=active_only,
            batch_size=batch_size,
        )
        try:
            if standard_only:
                result = await _search_embedding_candidates(
                    emb_adapter.async_search_batch, vocab, **options
                )
            else:
                result = await emb_adapter.async_search_batch(
                    standard_only=False, **options
                )
        except NotImplementedError as exc:
            raise GroundworkersError("BACKEND_UNAVAIL", str(exc)) from exc
        warnings = result.setdefault("warnings", [])
        dropped = result.pop("dropped_not_in_vocabulary", None) or [0] * len(
            valid_queries
        )
        rows_by_query = iter(zip(result["results"], dropped, strict=True))
        items = []
        for index, query in enumerate(queries):
            if not query.strip():
                error = GroundworkersError(
                    "INVALID_INPUT",
                    "Query must be non-empty.",
                    target=f"queries.{index}",
                    hint="Supply search text for this item.",
                )
                items.append(
                    {
                        "status": "error",
                        "results": [],
                        "requested": limit,
                        "returned": 0,
                        "error": error.to_dict(),
                    }
                )
                continue
            rows, count = next(rows_by_query)
            items.append(
                {
                    "status": "ok" if rows else "no_match",
                    "results": rows,
                    **embedding_result_count(
                        limit,
                        len(rows),
                        warnings,
                        label=f"Query {index + 1}",
                        dropped_not_in_vocabulary=count,
                    ),
                }
            )
        result["query_texts"] = queries
        result["results"] = items
        if len(valid_queries) < len(queries):
            result["status"] = "partial"
        else:
            result["status"] = (
                "ok" if any(item["results"] for item in items) else "no_match"
            )
        return fit_search_reply(result, "results")

    @server.tool(
        "embedding_encode",
        toolsets=(Toolset.OFFLINE,),
        required_backends=("omop_emb",),
        cost_class="point",
        data_class="vocabulary",
    )
    async def embedding_encode(
        text: str,
    ) -> dict[str, Any]:
        """Return the raw embedding vector for a text, using the configured embedding model. For
        diagnostics only: embedding_search encodes internally. The vector is large."""
        if not text.strip():
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "text must be a non-empty string",
            }
        try:
            return await emb_adapter.async_encode(text=text)
        except GroundworkersError as exc:
            return exc.to_dict()
