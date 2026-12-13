from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

from pydantic import Field

from groundworkers.adapters.omop_emb import CandidateSearchLimits, OmopEmbAdapter
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.params import ResultLimit
from groundworkers.base.results import EmbeddingResultCount, embedding_result_count
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.base.workers import run_blocking, run_in_worker
from groundworkers.services.mapping import (
    EMBEDDING_CANDIDATE_WINDOW,
    postfilter_standard_candidates,
)
from groundworkers.services.vocab import VocabService
from groundworkers.toolsets import Toolset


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
    active_only: bool,
    **kwargs: Any,
) -> dict[str, Any]:
    if vocab is None:
        raise GroundworkersError(
            "BACKEND_UNAVAIL",
            "The vocabulary service is required for standard-only embedding search.",
        )
    domain = await run_blocking(vocab.resolve_domain, domain)
    result = await search(
        limit=CandidateSearchLimits(max(limit, EMBEDDING_CANDIDATE_WINDOW), limit),
        domain=domain,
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


def _batch_result_counts(
    limit: int, queries: list[str], result: dict[str, Any]
) -> list[EmbeddingResultCount]:
    """Count each query's results, moving its drop count into the count entry."""
    warnings = result.setdefault("warnings", [])
    dropped = result.pop("dropped_not_in_vocabulary", None) or [0] * len(queries)
    return [
        embedding_result_count(
            limit,
            len(rows),
            warnings,
            label=f"query {index} ({query!r})",
            dropped_not_in_vocabulary=count,
        )
        for index, (query, rows, count) in enumerate(
            zip(queries, result["results"], dropped, strict=True), start=1
        )
    ]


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
    )
    async def embedding_search(
        query: Annotated[str, Field(description="Text to search for by meaning.")],
        limit: Annotated[ResultLimit, Field(description="Maximum results.")] = 10,
        domain: Annotated[
            str | None, Field(description="OMOP domain_id filter.")
        ] = None,
        vocabulary: Annotated[
            str | None, Field(description="Exact vocabulary_id filter.")
        ] = None,
        standard_only: Annotated[
            bool, Field(description="Only standard concepts.")
        ] = False,
        active_only: Annotated[
            bool, Field(description="Exclude retired concepts.")
        ] = True,
    ) -> dict[str, Any]:
        """Semantic search by meaning. Use it for abbreviations, paraphrases, misspellings or
        non-English terms that word-based search misses. Similar meaning is not equivalence:
        confirm hits with concept_get and the hierarchy.
        Compare returned with requested before treating a short list as evidence that nothing fits."""
        if not query.strip():
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "query must be a non-empty string",
            }
        options = _SingleSearchOptions(
            query=query,
            limit=limit,
            domain=domain,
            vocabulary=vocabulary,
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
            return {"error": True, "code": "BACKEND_UNAVAIL", "message": str(exc)}
        except GroundworkersError as exc:
            return exc.to_dict()
        result.update(
            embedding_result_count(
                limit,
                len(result["results"]),
                result.setdefault("warnings", []),
                dropped_not_in_vocabulary=result.pop("dropped_not_in_vocabulary", 0),
            )
        )
        return result

    @server.tool(
        "embedding_search_batch",
        toolsets=(
            Toolset.EMBEDDING,
            Toolset.SEARCH,
        ),
        required_backends=("omop_emb",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    async def embedding_search_batch(
        queries: list[str],
        limit: Annotated[
            ResultLimit, Field(description="Maximum results per query.")
        ] = 10,
        domain: str | None = None,
        vocabulary: str | None = None,
        standard_only: bool = False,
        active_only: bool = True,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Search the embedding index for multiple queries in one batch.

        All queries share the same search filters. Use separate calls when
        domain, vocabulary, or model constraints differ.
        For each query, compare returned with requested before treating a short list as evidence that nothing fits.
        """
        if not queries:
            raise GroundworkersError("INVALID_INPUT", "queries must be non-empty")
        if len(queries) > 256:
            raise GroundworkersError(
                "INVALID_INPUT", "queries must contain at most 256 entries"
            )
        if any(not query.strip() for query in queries):
            raise GroundworkersError(
                "INVALID_INPUT", "queries must not contain empty strings"
            )
        if batch_size <= 0 or batch_size > 128:
            raise GroundworkersError(
                "INVALID_INPUT", "batch_size must be between 1 and 128"
            )
        options = _BatchSearchOptions(
            queries=queries,
            limit=limit,
            domain=domain,
            vocabulary=vocabulary,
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
        except GroundworkersError as exc:
            return exc.to_dict()
        result["result_counts"] = _batch_result_counts(limit, queries, result)
        return result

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
