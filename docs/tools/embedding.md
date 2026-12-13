# Embedding Tools

Five tools expose the embedding index. They require `embedding_model_name` and `vector_store_name` in `[tools.groundworkers]`.

## `embedding_index_status`

Returns the status of the embedding backend and all registered models. Takes no arguments.

**Response**:
```json
{
  "available": true,
  "backend_type": "pgvector",
  "models": [
    {
      "model_name": "qwen3-embedding:0.6b",
      "provider": "OLLAMA",
      "dimensions": 1024,
      "index_type": "FLAT",
      "concept_count": 438924
    }
  ]
}
```

When the backend is unavailable or no models are registered, `"available"` is `false` and `"models"` is an empty array. This tool never returns an error dict — it degrades gracefully. A legacy registry, misplaced registry, or missing model table is reported in `detail` with a specific explanation.

Groundworkers opens the store through omop-emb's read-only reader for status and query tools. A pre-3.0 store reports `LEGACY_REGISTRY`. The migration script is tracked in oa-configurator issue #40; once it ships, Groundworkers will show omop-emb's migration command. Groundworkers does not migrate the store.

## `embedding_neighbours`

Returns the nearest embedding-space neighbours for one OMOP concept by looking up its existing vector in the index.

By default `standard_only` and `active_only` are both `true`, matching the partial HNSW index predicate. Set either to `false` to widen the result set.

```json
{"concept_id": 4119419, "limit": 10}
```

`limit` accepts `[1, 50]`; values outside the range are rejected. The configured embedding model is used.

**Response**:
```json
{
  "query_concept_id": 4119419,
  "model_name": "qwen3-embedding:0.6b",
  "results": [
    {"concept_id": ..., "concept_name": "...", "similarity": 0.943, "is_standard": true, "is_active": true}
  ],
  "dropped_not_in_vocabulary": 0
}
```

Returns `NOT_FOUND` if the concept is not present in the embedding index. `dropped_not_in_vocabulary` is described in [Concepts missing from the CDM](#concepts-missing-from-the-cdm); the query concept itself is never counted.

## `embedding_search`

Encodes a text query on the fly and returns the nearest concepts by vector similarity.

```json
{
  "query": "lung adenocarcinoma",
  "limit": 10,
  "domain_id": "Condition",
  "vocabulary_id": "SNOMED",
  "standard_only": true,
  "active_only": true
}
```

All parameters except `query` are optional.

Compare `returned` with `requested` before treating a short list as evidence that nothing fits. `requested` is the effective limit (1–50), and `returned` counts the results after filtering. A short list adds a warning. It can mean fewer concepts match, the index scan stopped early, or standard-only filtering removed results. `dropped_not_in_vocabulary` counts hits removed because the CDM lacks them; see [Concepts missing from the CDM](#concepts-missing-from-the-cdm).

With `standard_only=true`, search can retrieve non-standard concepts and then replace them with standard OMOP `Maps to` targets in the requested domain. `vocabulary_id` scopes source retrieval, so a standard target can come from another vocabulary. Mapped candidates identify the source and embedding similarity in `reached_via`. A warning names up to three targets outside the requested domain. A standard-only lookup adds candidates if the wider search found fewer distinct in-domain standard hits than the requested `limit`.

!!! warning "Requires a configured embedding model"
    `embedding_search` must encode the query string using a live embedding model.
    Configure `embedding_model_name` in `[tools.groundworkers]` and give its
    `[models.*]` entry a provider in `[providers.*]`. Without a live model client,
    the tool returns `BACKEND_UNAVAIL`.

## `embedding_search_batch`

Encodes and searches multiple query strings in one provider/index operation. The results are aligned with the input order, so `results[i]` belongs to
`queries[i]`.

```json
{
  "queries": ["lung adenocarcinoma", "type 2 diabetes"],
  "limit": 5,
  "domain_id": "Condition",
  "standard_only": true,
  "active_only": true,
  "batch_size": 32
}
```

All queries in a call share the same domain, vocabulary, configured model, and concept filters. Partition queries before calling when those constraints differ. The MCP wrapper accepts at most 256 queries; `batch_size` is the provider batch size and is bounded to 1–128.

With `standard_only=true`, each query uses the same post-filter as `embedding_search`. `results[i]` contains the item's status, hits, and counts. A batch with some failed items has status `partial` and each failed item carries its error. If `truncation` is present, use a smaller batch to retrieve the remaining items.

## Concepts missing from the CDM

The vector store is a separate database from the CDM. It can hold vectors for concepts that the served CDM has no `concept` row for, for example when the store was built with a delta vocabulary that this site does not install. The search tools drop those hits and search again with a larger k, up to 1,000, until the requested number of concepts in the CDM is found or the store has no more matches. The order and scores of the remaining hits are unchanged.

`dropped_not_in_vocabulary` is the number of dropped hits that ranked ahead of the last returned result. Each one would otherwise have taken a result slot. A non-zero count means the store and the CDM were built from different vocabulary releases. The server also logs the count and the dropped hits' vocabulary IDs at INFO level.

The `concept_candidate_bundle` embedding channel drops these hits in the same way and reports `dropped_not_in_vocabulary` in its channel summary. The embedding tier of `concept_ground` drops them too, without reporting a count.

## `embedding_encode`

Encodes a text string into one query embedding vector.

```json
{
  "text": "lung adenocarcinoma"
}
```

**Response**:
```json
{
  "text": "lung adenocarcinoma",
  "model_name": "qwen3-embedding:0.6b",
  "dimensions": 1024,
  "vector": [0.0123, -0.0441, ...]
}
```

Like `embedding_search`, this requires a configured `embedding_model_name` and a live provider client. Encoding accepts only that configured live model, even when other models are registered for stored-vector operations.
