from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
from omop_emb import (
    EmbeddingConceptFilter,
    EmbeddingModelRecord,
    EmbeddingReaderInterface,
    EmbeddingRole,
    IndexConfig,
    MetricType,
)
from omop_emb.backends import EmbeddingStoreReader
from omop_llm import ModelBackend
from sqlalchemy.orm import Session

from groundworkers.adapters._vocabulary_search import (
    KnownConceptIds,
    MatchRows,
    NearestSearch,
    VocabularySearch,
    concept_ids_in_vocabulary,
    log_dropped_hits,
    nearest_in_vocabulary,
)
from groundworkers.base.concept_payload import serialise_nearest_match
from groundworkers.base.errors import GroundworkersError, embedding_store_error
from groundworkers.base.lazy import LazyValue
from groundworkers.base.results import enum_value
from groundworkers.base.workers import run_blocking, run_in_worker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateSearchLimits:
    """Retrieval limits for a wider search followed by standard-only backfill."""

    valid: int
    standard: int


class OmopEmbAdapter:
    """Expose stored-vector and live-query operations through public omop-emb APIs.

    Stored-neighbour operations require only the vector-store backend. Text search
    and encoding additionally require the one model backend resolved for this
    Groundworkers process.
    """

    def __init__(
        self,
        *,
        backend_factory: Callable[[], EmbeddingStoreReader],
        backend_type: str | None,
        default_model_name: str | None = None,
        model_backend_factory: Callable[[], ModelBackend] | None = None,
        cdm_session_factory: Callable[[], Session] | None = None,
        faiss_cache_dir: str | None = None,
        configuration_detail: str | None = None,
    ) -> None:
        self._backend_type = backend_type
        self._default_model_name = default_model_name
        self._cdm_session_factory = cdm_session_factory
        self._faiss_cache_dir = faiss_cache_dir
        self._configuration_detail = configuration_detail
        self._backend = LazyValue(backend_factory)
        self._model_backend = LazyValue(model_backend_factory) if model_backend_factory else None
        self._reader_cache: dict[tuple[str, str, str], EmbeddingReaderInterface] = {}
        self._reader_cache_lock = threading.Lock()

    def is_available(self) -> bool:
        """Return whether the store is reachable and has a registered model."""

        return bool(self.index_status()["available"])

    def has_model_backend(self) -> bool:
        """Return whether live text encoding has a configured model backend."""

        return self._model_backend is not None

    def probe_live_query(self) -> tuple[bool, str | None]:
        """Smoke-test the configured model with one real query embedding.

        ``index_status`` intentionally checks only the vector store and model
        registry. This probe verifies the separate capability used by
        ``embedding_search`` and graph embedding resolution.
        """

        try:
            result = self.encode("groundworkers health check", model_name=None)
            vector = result.get("vector")
            if not isinstance(vector, list) or not vector:
                return False, "Embedding provider returned an empty vector."
            return True, None
        except GroundworkersError as exc:
            return False, exc.message
        except Exception as exc:
            return False, f"Embedding query probe failed with {type(exc).__name__}."

    async def async_probe_live_query(self) -> tuple[bool, str | None]:
        """Smoke-test query encoding with the model backend's async client."""

        try:
            result = await self.async_encode("groundworkers health check", model_name=None)
            vector = result.get("vector")
            if not isinstance(vector, list) or not vector:
                return False, "Embedding provider returned an empty vector."
            return True, None
        except GroundworkersError as exc:
            return False, exc.message
        except Exception as exc:
            return False, f"Embedding query probe failed with {type(exc).__name__}."

    def close(self) -> None:
        """Release cached readers, storage, and model backends."""

        with self._reader_cache_lock:
            self._reader_cache.clear()
            backend = self._backend.clear()
            if self._model_backend is not None:
                self._model_backend.clear()
        close_backend = getattr(backend, "close", None)
        if callable(close_backend):
            close_backend()

    def resolve_model_name(self, model_name: str | None = None) -> str:
        """Resolve a caller-supplied or configured registered model name."""

        return self._resolve_model_record(model_name).model_name

    def index_status(self) -> dict[str, Any]:
        """Return a secret-safe snapshot of store and registry availability."""

        try:
            backend = self._get_backend()
            records = backend.get_registered_models()
            models: list[dict[str, Any]] = []
            for record in records:
                concept_count = backend.get_embedding_count(model_name=record.model_name)
                models.append(
                    {
                        "model_name": record.model_name,
                        "provider": enum_value(record.provider_type),
                        "dimensions": int(record.dimensions),
                        "index_type": enum_value(record.index_type),
                        "concept_count": int(concept_count),
                    }
                )
            status = {
                "available": bool(models),
                "backend_type": self._backend_type
                or self._backend_type_from_backend(backend),
                "models": models,
                "model_backend_configured": self.has_model_backend(),
            }
            if self._configuration_detail is not None:
                status["detail"] = self._configuration_detail
            return status
        except GroundworkersError as exc:
            detail = exc.message
        except Exception as exc:
            translated = embedding_store_error(exc)
            if translated is not None:
                detail = translated.message
            else:
            # Broad except: converted to a safe status category.
                detail = f"Embedding store inspection failed with {type(exc).__name__}."
        return {
            "available": False,
            "backend_type": self._backend_type,
            "models": [],
            "model_backend_configured": self.has_model_backend(),
            "detail": detail,
        }

    def probe_store(self) -> dict[str, Any]:
        """Check store and registry availability without scanning vector rows."""
        try:
            backend = self._get_backend()
            records = backend.get_registered_models()
            return {
                "available": bool(records),
                "backend_type": self._backend_type
                or self._backend_type_from_backend(backend),
                "model_count": len(records),
                "model_backend_configured": self.has_model_backend(),
            }
        except GroundworkersError as exc:
            detail = exc.message
        except Exception as exc:
            translated = embedding_store_error(exc)
            if translated is not None:
                detail = translated.message
            else:
                detail = f"Embedding store inspection failed with {type(exc).__name__}."
        return {
            "available": False,
            "backend_type": self._backend_type,
            "model_count": 0,
            "model_backend_configured": self.has_model_backend(),
            "detail": detail,
        }

    def get_neighbours(
        self,
        concept_id: int,
        limit: int,
        model_name: str | None = None,
        standard_only: bool = True,
        active_only: bool = True,
    ) -> dict[str, Any]:
        """Return stored-vector neighbours without calling the model provider.

        The pgvector HNSW index is partial on ``is_standard AND is_valid``. This
        method defaults to that indexed set. Pass ``standard_only=False`` to include
        non-standard neighbours, at the cost of a full scan.
        """

        record = self._resolve_model_record(model_name)
        reader = self._build_reader(record)
        try:
            vectors = reader.get_embeddings_by_concept_ids((concept_id,))
        except ValueError as exc:
            raise GroundworkersError(
                "NOT_FOUND",
                f"Concept {concept_id} is not present in the embedding index",
            ) from exc
        except Exception as exc:
            _raise_embedding_store_error(exc)
            raise
        if concept_id not in vectors:
            raise GroundworkersError(
                "NOT_FOUND",
                f"Concept {concept_id} is not present in the embedding index",
            )

        vector = np.asarray(vectors[concept_id], dtype=float).reshape(1, -1)
        found = _search_embeddings(
            reader,
            query_embedding=vector,
            concept_filter=self._build_concept_filter(
                standard_only=standard_only,
                active_only=active_only,
            ),
            limit=limit + 1,
            faiss_index_config=record.index_config,
            known_concept_ids=self._vocabulary_check(),
        )
        matches = found.rows[0] if found.rows else ()
        dropped = tuple(
            hit for hit in found.dropped[0] if hit.concept_id != concept_id
        )
        log_dropped_hits("embedding_neighbours", (dropped,))
        results = [
            self._serialise_nearest_match(match)
            for match in matches
            if getattr(match, "concept_id", None) != concept_id
        ][:limit]
        return {
            "query_concept_id": concept_id,
            "model_name": record.model_name,
            "results": results,
            "dropped_not_in_vocabulary": len(dropped),
        }

    def search(
        self,
        query: str,
        limit: int | CandidateSearchLimits,
        domain: str | None,
        vocabulary: str | None,
        standard_only: bool,
        active_only: bool,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Encode a query with the configured model and search its registered index."""

        record = self._resolve_model_record(model_name)
        model_backend = self._model_backend_for(record)
        reader = self._build_reader(record)
        concept_filter = self._build_concept_filter(
            domain=domain,
            vocabulary=vocabulary,
            standard_only=standard_only,
            active_only=active_only,
        )
        try:
            found = _search_embeddings(
                reader,
                query_embedding=EmbeddingReaderInterface.generate_embeddings(
                    model_backend, (query,), role=EmbeddingRole.QUERY
                ),
                concept_filter=concept_filter,
                limit=limit,
                faiss_index_config=record.index_config,
                known_concept_ids=self._vocabulary_check(),
            )
        except GroundworkersError:
            raise
        except Exception as exc:
            _raise_embedding_store_error(exc)
            logger.exception(
                "Embedding search failed for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model could not encode the query.",
            ) from exc
        return self._single_search_payload(query, record.model_name, found)

    def encode(self, text: str, model_name: str | None) -> dict[str, Any]:
        """Encode text with the configured model backend."""

        record = self._resolve_model_record(model_name)
        model_backend = self._model_backend_for(record)
        try:
            array = EmbeddingReaderInterface.generate_embeddings(
                model_backend,
                text,
                role=EmbeddingRole.QUERY,
            )
        except RuntimeError as exc:
            logger.exception(
                "Embedding encode returned an invalid result for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "QUERY_ERROR",
                "The configured embedding model returned invalid vectors.",
            ) from exc
        except Exception as exc:
            _raise_embedding_store_error(exc)
            logger.exception(
                "Embedding encode failed for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model could not encode the text.",
            ) from exc
        row = array[0]
        return {
            "text": text,
            "model_name": record.model_name,
            "dimensions": int(row.shape[0]),
            "vector": row.tolist(),
        }

    async def async_search(
        self,
        query: str,
        limit: int | CandidateSearchLimits,
        domain: str | None,
        vocabulary: str | None,
        standard_only: bool,
        active_only: bool,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Encode a query asynchronously, then search the registered index."""

        record = await run_blocking(self._resolve_model_record, model_name)
        model_backend = self._model_backend_for(record)
        reader = await run_blocking(self._build_reader, record)
        concept_filter = self._build_concept_filter(
            domain=domain,
            vocabulary=vocabulary,
            standard_only=standard_only,
            active_only=active_only,
        )
        try:
            vectors = await model_backend.async_embed_texts(
                [query],
                role=EmbeddingRole.QUERY,
            )
            found = await run_blocking(
                _search_embeddings,
                reader,
                query_embedding=_embedding_array(vectors, expected_rows=1),
                concept_filter=concept_filter,
                limit=limit,
                faiss_index_config=record.index_config,
                known_concept_ids=self._vocabulary_check(),
            )
        except GroundworkersError:
            raise
        except Exception as exc:
            _raise_embedding_store_error(exc)
            logger.exception(
                "Async embedding search failed for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model could not encode the query.",
            ) from exc
        return self._single_search_payload(query, record.model_name, found)

    async def async_search_batch(
        self,
        queries: list[str],
        limit: int | CandidateSearchLimits,
        domain: str | None,
        vocabulary: str | None,
        standard_only: bool,
        active_only: bool,
        model_name: str | None = None,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Encode and search multiple queries in one provider/index operation.

        The query filters are intentionally shared across the batch. Callers with
        different domain or vocabulary constraints should partition their inputs
        first, then merge the aligned results by their own item identifiers.
        """
        if not queries:
            raise GroundworkersError("INVALID_INPUT", "queries must be non-empty")
        if any(not query.strip() for query in queries):
            raise GroundworkersError(
                "INVALID_INPUT", "queries must not contain empty strings"
            )
        if batch_size <= 0:
            raise GroundworkersError("INVALID_INPUT", "batch_size must be positive")

        record = await run_blocking(self._resolve_model_record, model_name)
        model_backend = self._model_backend_for(record)
        reader = await run_blocking(self._build_reader, record)
        concept_filter = self._build_concept_filter(
            domain=domain,
            vocabulary=vocabulary,
            standard_only=standard_only,
            active_only=active_only,
        )
        try:
            vectors = await model_backend.async_embed_texts(
                queries,
                role=EmbeddingRole.QUERY,
                batch_size=batch_size,
            )
            query_embeddings = _embedding_array(vectors, expected_rows=len(queries))
            # Database/FAISS search is synchronous in omop-emb. Keep it off the
            # event loop while the provider-facing part remains natively async.
            found = await run_in_worker(
                _search_embeddings,
                reader,
                query_embedding=query_embeddings,
                concept_filter=concept_filter,
                limit=limit,
                faiss_index_config=record.index_config,
                known_concept_ids=self._vocabulary_check(),
            )
        except GroundworkersError:
            raise
        except Exception as exc:
            _raise_embedding_store_error(exc)
            logger.exception(
                "Async batch embedding search failed for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model could not search the batch.",
            ) from exc

        if len(found.rows) != len(queries):
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The embedding index returned misaligned batch results.",
            )

        log_dropped_hits("embedding_search_batch", found.dropped)
        return {
            "query_texts": queries,
            "model_name": record.model_name,
            "results": [
                [self._serialise_nearest_match(match) for match in matches]
                for matches in found.rows
            ],
            "dropped_not_in_vocabulary": [len(row) for row in found.dropped],
        }

    async def async_encode(
        self, text: str, model_name: str | None = None
    ) -> dict[str, Any]:
        """Encode text with the model backend's native async API."""

        record = await run_blocking(self._resolve_model_record, model_name)
        model_backend = self._model_backend_for(record)
        try:
            vectors = await model_backend.async_embed_texts(
                [text],
                role=EmbeddingRole.QUERY,
            )
            array = _embedding_array(vectors, expected_rows=1)
        except RuntimeError as exc:
            logger.exception(
                "Async embedding encode returned an invalid result for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "QUERY_ERROR",
                "The configured embedding model returned invalid vectors.",
            ) from exc
        except Exception as exc:
            logger.exception(
                "Async embedding encode failed for model %r",
                record.model_name,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model could not encode the text.",
            ) from exc
        row = array[0]
        return {
            "text": text,
            "model_name": record.model_name,
            "dimensions": int(row.shape[0]),
            "vector": row.tolist(),
        }

    def score_concept_vectors(
        self, query: str, concept_ids: tuple[int, ...]
    ) -> dict[int, float]:
        """Score requested stored vectors without querying the neighbour index."""
        try:
            record = self._resolve_model_record(None)
            array = EmbeddingReaderInterface.generate_embeddings(
                self._model_backend_for(record), query, role=EmbeddingRole.QUERY
            )
            return self._score_concept_vectors(record, array[0], concept_ids)
        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "Could not rank answers with the configured embeddings."
            ) from exc

    async def async_score_concept_vectors(
        self, query: str, concept_ids: tuple[int, ...]
    ) -> dict[int, float]:
        """Use native async query encoding before comparing the requested vectors."""
        try:
            record = await run_blocking(self._resolve_model_record, None)
            vectors = await self._model_backend_for(record).async_embed_texts(
                [query], role=EmbeddingRole.QUERY
            )
            query_vector = _embedding_array(vectors, expected_rows=1)[0]
            return await run_blocking(self._score_concept_vectors, record, query_vector, concept_ids)
        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "BACKEND_UNAVAIL", "Could not rank answers with the configured embeddings."
            ) from exc

    def _score_concept_vectors(
        self,
        record: EmbeddingModelRecord,
        query_vector: np.ndarray,
        concept_ids: tuple[int, ...],
    ) -> dict[int, float]:
        reader = self._build_reader(record)
        stored = reader.get_embeddings_by_concept_ids(concept_ids)
        query_norm = np.linalg.norm(query_vector)
        scores: dict[int, float] = {}
        for concept_id in concept_ids:
            vector = stored.get(concept_id)
            if vector is None or vector.shape != query_vector.shape:
                continue
            scale = query_norm * np.linalg.norm(vector)
            if scale:
                score = float(np.dot(query_vector, vector) / scale)
                if np.isfinite(score):
                    scores[concept_id] = score
        return scores

    def _vocabulary_check(self) -> KnownConceptIds | None:
        """CDM membership check for embedding hits; ``None`` without a CDM."""

        factory = self._cdm_session_factory
        if factory is None:
            return None
        return partial(concept_ids_in_vocabulary, factory)

    def _single_search_payload(
        self, query: str, model_name: str, found: VocabularySearch
    ) -> dict[str, Any]:
        log_dropped_hits("embedding_search", found.dropped)
        matches = found.rows[0] if found.rows else ()
        return {
            "query_text": query,
            "model_name": model_name,
            "results": [self._serialise_nearest_match(match) for match in matches],
            "dropped_not_in_vocabulary": len(found.dropped[0]),
        }

    def _get_backend(self) -> EmbeddingStoreReader:
        try:
            return self._backend.get()
        except Exception as exc:
            translated = embedding_store_error(exc)
            if translated is not None:
                raise translated from exc
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding store is unavailable.",
            ) from exc

    def _resolve_model_record(self, model_name: str | None) -> EmbeddingModelRecord:
        backend = self._get_backend()
        requested_name = model_name or self._default_model_name
        try:
            records = backend.get_registered_models(model_name=requested_name)
        except Exception as exc:
            translated = embedding_store_error(exc)
            if translated is not None:
                raise translated from exc
            raise
        if requested_name is not None:
            if not records:
                raise GroundworkersError(
                    "NOT_FOUND",
                    f"Embedding model {requested_name!r} is not registered",
                )
            return records[0]
        if len(records) == 1:
            return records[0]
        if not records:
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "No embedding models are registered in the configured store",
            )
        raise GroundworkersError(
            "BACKEND_UNAVAIL",
            "Choose a model because the configured store contains multiple models",
        )

    def _build_reader(self, record: EmbeddingModelRecord) -> EmbeddingReaderInterface:
        metric_type = record.metric_type or MetricType.COSINE
        provider_type = enum_value(record.provider_type) or "ollama"
        cache_key = (record.model_name, str(metric_type), provider_type)
        with self._reader_cache_lock:
            cached = self._reader_cache.get(cache_key)
            if cached is not None:
                return cached

            try:
                reader = EmbeddingReaderInterface(
                    model=record.model_name,
                    backend=self._get_backend(),
                    metric_type=metric_type,
                    cdm_session_factory=self._cdm_session_factory,
                    provider_type=provider_type,
                    faiss_cache_dir=self._faiss_cache_dir,
                )
            except Exception as exc:
                _raise_embedding_store_error(exc)
                raise
            self._reader_cache[cache_key] = reader
            return reader

    def _model_backend_for(self, record: EmbeddingModelRecord) -> ModelBackend:
        if self._model_backend is None:
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "Live query encoding requires a configured embedding model.",
            )
        try:
            backend = self._model_backend.get()
        except Exception as exc:
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                "The configured embedding model is unavailable.",
            ) from exc

        configured_provider = backend.provider
        record_provider = enum_value(record.provider_type)
        if (
            record.model_name != backend.model
            or record_provider != configured_provider
        ):
            raise GroundworkersError(
                "INVALID_INPUT",
                "Live query encoding can only use the configured embedding model; "
                "use other registered models for stored-vector operations.",
            )
        return backend

    @staticmethod
    def _build_concept_filter(
        *,
        domain: str | None = None,
        vocabulary: str | None = None,
        standard_only: bool = False,
        active_only: bool = False,
    ) -> EmbeddingConceptFilter:
        return EmbeddingConceptFilter(
            domains=(domain,) if domain else None,
            vocabularies=(vocabulary,) if vocabulary else None,
            require_standard=standard_only,
            require_active=active_only,
        )

    @staticmethod
    def _backend_type_from_backend(backend: EmbeddingStoreReader) -> str | None:
        return enum_value(getattr(backend, "backend_type", None))

    @staticmethod
    def _serialise_nearest_match(match: Any) -> dict[str, Any]:
        """Embedding hit payload. Shape owned by ``base.concept_payload``."""
        return serialise_nearest_match(match)


def _embedding_array(vectors: object, *, expected_rows: int) -> np.ndarray:
    result = np.asarray(vectors)
    if result.ndim != 2:
        raise RuntimeError(f"Expected 2-D embedding array, got shape {result.shape}")
    if result.shape[0] != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} embeddings, got {result.shape[0]}")
    return result


def _search_embeddings(
    reader: EmbeddingReaderInterface,
    *,
    query_embedding: np.ndarray,
    concept_filter: EmbeddingConceptFilter,
    limit: int | CandidateSearchLimits,
    faiss_index_config: IndexConfig | None,
    known_concept_ids: KnownConceptIds | None = None,
) -> VocabularySearch:
    def nearest(filter_: EmbeddingConceptFilter) -> NearestSearch:
        def search(vectors: np.ndarray, k: int) -> MatchRows:
            return reader.get_nearest_concepts(
                query_embedding=vectors,
                concept_filter=filter_,
                k=k,
                faiss_index_config=faiss_index_config,
            )

        return search

    if isinstance(limit, int):
        return nearest_in_vocabulary(
            nearest(concept_filter), query_embedding, limit, known_concept_ids
        )

    empty = ((),) * len(query_embedding)
    valid = nearest_in_vocabulary(
        nearest(replace(concept_filter, require_standard=False)),
        query_embedding,
        limit.valid,
        known_concept_ids,
    )
    candidates = valid.rows or empty
    if len(candidates) != len(query_embedding):
        raise GroundworkersError(
            "BACKEND_UNAVAIL", "The embedding index returned misaligned batch results."
        )

    # A filtered approximate search can exhaust its scan before filling k.
    domains = {domain.casefold() for domain in concept_filter.domains or ()}
    backfill_indices = [
        index
        for index, hits in enumerate(candidates)
        if len(
            {
                hit.concept_id
                for hit in hits
                if hit.is_standard
                and (not domains or (hit.domain_id or "").casefold() in domains)
            }
        )
        < limit.standard
    ]
    backfill_by_index = {}
    dropped_by_index = {}
    if backfill_indices:
        vectors = (
            query_embedding
            if len(backfill_indices) == len(query_embedding)
            else query_embedding[backfill_indices]
        )
        backfill = nearest_in_vocabulary(
            nearest(concept_filter), vectors, limit.standard, known_concept_ids
        )
        if backfill.rows:
            if len(backfill.rows) != len(backfill_indices):
                raise GroundworkersError(
                    "BACKEND_UNAVAIL",
                    "The embedding index returned misaligned batch results.",
                )
            backfill_by_index = dict(zip(backfill_indices, backfill.rows, strict=True))
        dropped_by_index = dict(zip(backfill_indices, backfill.dropped, strict=True))

    merged = []
    dropped = []
    for index, hits in enumerate(candidates):
        rows = {hit.concept_id: hit for hit in hits}
        for hit in backfill_by_index.get(index, ()):
            rows.setdefault(hit.concept_id, hit)
        merged.append(tuple(rows.values()))
        ghosts = {hit.concept_id: hit for hit in valid.dropped[index]}
        for hit in dropped_by_index.get(index, ()):
            ghosts.setdefault(hit.concept_id, hit)
        dropped.append(tuple(ghosts.values()))
    return VocabularySearch(tuple(merged), tuple(dropped))


def _raise_embedding_store_error(exc: BaseException) -> None:
    translated = embedding_store_error(exc)
    if translated is not None:
        raise translated from exc
