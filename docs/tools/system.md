# System Tools

Two tools report on overall availability and the OMOP vocabulary catalogue for a `groundworkers` deployment. `system_status` remains available during backend outages; the catalogue requires the graph backend.

## `system_status`

Returns health for `omop_graph`, `omop_emb` and `llm`, the names of loaded plugins, and short reasons for plugin failures. Takes no arguments. Each backend has `available`, `detail`, `checked_at` and `hidden_tools` fields. Unconfigured backends report `available: false` and `detail: "not configured"`.

**Example from a stdio run with the graph database unavailable**:

```json
{
  "omop_graph": {
    "available": false,
    "detail": "Cannot connect to database (OperationalError).",
    "checked_at": "2026-12-07T13:41:45.710613+00:00",
    "hidden_tools": [
      "concept_ancestors", "concept_associations", "concept_by_code",
      "concept_candidate_bundle", "concept_descendants", "concept_equivalency_path",
      "concept_extended_inheritance", "concept_get", "concept_ground", "concept_list",
      "concept_map_to_standard", "concept_map_to_value", "concept_mapping_context",
      "concept_navigate_to_standard", "concept_nearest_standard_ancestor",
      "concept_neighbors", "concept_path", "concept_relationships",
      "concept_resolve_mapping_expression", "concept_search_exact",
      "concept_search_fulltext", "concept_search_normalized",
      "concept_shared_standard_ancestor", "system_vocabulary_catalogue"
    ],
    "fulltext_available": null,
    "fulltext_detail": null,
    "embedding_resolver_active": false,
    "db_connected": false
  }
}
```

When a backend is unavailable, its `hidden_tools` field lists registered tools that require it. In another real run, the LLM component reported:

```json
{
  "llm": {
    "available": false,
    "detail": "Provider did not respond to a model listing.",
    "checked_at": "2026-12-07T13:37:06.339852+00:00",
    "hidden_tools": ["domain_classify", "source_plan_assisted", "text_decompose", "text_disambiguate", "text_mapping_cleanup", "text_normalize"],
    "provider": "vllm",
    "default_model": "Qwen2.5-7B-Instruct-AWQ",
    "structured_output_supported": false
  }
}
```

The server checks configured backends during startup with a 5-second limit. When a client lists tools, results older than 30 seconds are checked again with a 2-second limit. A shared HTTP server can therefore expose recovered tools without a restart. A tool call made while its required backend is unavailable returns a retryable `BACKEND_UNAVAIL` error.

`overall` is one of:

- `healthy` when all configured backends are available
- `degraded` when some configured backends are available
- `unavailable` when no configured backend is available

`components` lists all three backends and a `plugins` entry. Backend availability for configured backends determines `overall`. `plugin_tools_without_backend_requirements` names plugin tools whose metadata does not declare backend requirements. `plugins.loaded` lists plugin names, and `plugins.issues` maps names to short reasons why those plugins were skipped.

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
