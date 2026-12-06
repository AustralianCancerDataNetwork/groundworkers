# System Tools

Two tools report on overall availability and the OMOP vocabulary catalogue for a `groundworkers` deployment. Both are always registered.

## `system_status`

Returns the health of each configured backend, the names of loaded plugins, and short reasons for plugin failures. Takes no arguments.

**Response**:

```json
{
  "overall": "healthy",
  "components": {
    "omop_graph": {
      "available": true,
      "db_connected": true,
      "fulltext_available": true,
      "fulltext_detail": null,
      "embedding_resolver_active": true,
      "detail": null
    },
    "omop_emb": {
      "available": true,
      "backend_type": "pgvector",
      "model_count": 1,
      "model_backend_configured": true,
      "detail": null
    },
    "plugins": {
      "loaded": [],
      "issues": {}
    }
  }
}
```

When a configured chat model does not answer the startup check, the `llm` component reports the registration decision:

```json
{
  "llm": {
    "available": false,
    "tools_available": false,
    "hidden_tools": ["domain_classify", "source_plan_assisted", "text_decompose", "text_disambiguate", "text_mapping_cleanup", "text_normalize"],
    "startup_check_detail": "LLM health check timed out after 5 seconds."
  }
}
```

`tools_available` says whether the LLM-backed tools are exposed. `hidden_tools` lists the hidden names, and `startup_check_detail` explains the startup check result. This health check runs once when the server starts.

`overall` is one of:

- `healthy` when all configured backends are available
- `degraded` when some configured backends are available
- `unavailable` when no configured backend is available

`components` lists configured backends and a `plugins` entry. Backend availability determines `overall`. `plugins.loaded` lists plugin names, and `plugins.issues` maps names to short reasons why those plugins were skipped.

For `omop_graph`, `fulltext_available` reports the optional full-text capability independently of graph health. On DuckDB, a healthy graph reports `fulltext_available: false`. `fulltext_detail` explains why this capability is unavailable, when known.

For `omop_emb`, `available` means the vector store can be inspected and contains at least one registered model. `model_backend_configured` tells you whether live text search and encoding can call the configured embedding model. Stored-neighbour lookup can still work when this is `false`.

Use this tool when you want to confirm:

- whether the omop-graph backend is available
- whether embedding search is available
- whether the embedding tier of `concept_ground` is active

## `system_vocabulary_catalogue`

Returns vocabularies, domains, and concept classes from the OMOP vocabulary database.

This requires the omop-graph backend to be configured and returns `BACKEND_UNAVAIL` otherwise.

**Response**:

```json
{
  "vocabularies": [
    {"vocabulary_id": "SNOMED", "vocabulary_name": "SNOMED CT", "concept_count": 423891}
  ],
  "domains": [
    {"domain_id": "Condition", "domain_name": "Condition", "concept_count": 153240}
  ],
  "concept_classes": [
    {"concept_class_id": "Clinical Finding", "concept_class_name": "Clinical Finding"}
  ]
}
```

Clients often cache this response so they can present vocabulary and domain choices without re-querying the server repeatedly.
