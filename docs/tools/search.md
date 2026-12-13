# Search Tools

These tools expose lexical concept search with its retrieval signals. They are backed by `VocabService` and require shared OMOP vocabulary access.

`concept_ground` uses exact hits when possible and otherwise combines lexical and embedding hits. Use these tools to select a particular lexical strategy.

## Ground an answer

In a structured instrument, the question and answer carry meaning together. “No” means something different in a question about pain than in a question about medication use. When the vocabulary defines an answer list for a question, grounding uses that list to find the OMOP concept for the recorded response. Use it for questionnaire choices, categorical test results such as “non-reactive”, and vocabulary answer codes such as `LA15256-3`.

Call `concept_ground` with the answer text or vocabulary code in `query` and the question's OMOP concept ID in `question_concept_id`. Eligible answers come from the question's active outbound `Has Answer` relationships. Use an empty `parent_ids` list or omit it when supplying a question. The `domain_id`, `vocabulary_id`, `standard_only`, and `active_only` filters apply to the listed answers.

```json
{
  "query": "non-reactive",
  "question_concept_id": 586515
}
```

Check the top-level `status` before using a result. The `eligible_answer_count` field counts all list members that pass the filters, including those outside the returned results.

| Status | What it means |
| --- | --- |
| `ok` | One answer matched by exact code, exact name, exact synonym, or normalised name or synonym. See `match_step` for the step that matched. |
| `ambiguous` | Multiple answers tied at the best matching step. The results are suggestions for review. |
| `no_match` | See `reason`. `no_answer_list` returns no candidates. `no_matching_answer` can list eligible answers in `review_candidates`, up to `limit`. An unknown question ID returns `NOT_FOUND`. |

Embeddings can order tied answers or eligible members returned for review. They do not change `answer_status` or add candidates from outside the list. Without usable embeddings, review candidates appear in concept ID order, with no ranking implied. A failed vocabulary lookup returns a query error.

---

## `concept_search_exact`

Case-insensitive exact match of a query string against `concept_name` and (optionally) `concept_synonym_name`.
Name matches come first, followed by synonym matches. Each group is ordered by ascending concept
ID before the result limit is applied. A concept appears once.

```json
{
  "query": "lung cancer",
  "domain_id": "Condition",
  "vocabulary_id": null,
  "standard_only": false,
  "include_synonyms": true,
  "limit": 20
}
```

All parameters except `query` are optional. `limit` accepts `[1, 50]`; values outside the range are rejected.

Set `standard_only=true` to replace non-standard hits with their standard `Maps to` targets. In this mode `vocabulary_id` scopes source retrieval, and targets may come from another vocabulary. A warning identifies targets outside the requested domain. By default, retired concepts are excluded and `limit` is 25.

**Response**:
```json
{
  "query": "lung cancer",
  "status": "ok",
  "results": [
    {
      "concept_id": 4119419,
      "concept_name": "Malignant neoplasm of bronchus and lung",
      "concept_code": "363358000",
      "vocabulary_id": "SNOMED",
      "domain_id": "Condition",
      "concept_class_id": "Clinical Finding",
      "standard_concept": true,
      "invalid_reason": null,
      "match_source": "name",
      "matched_synonym": null
    }
  ]
}
```

`match_source` is `"name"` when `concept_name` matched, or `"synonym"` when a `concept_synonym_name` matched. `matched_synonym` contains the synonym string when `match_source` is `"synonym"`, otherwise `null`.

Name matches are returned before synonym matches. Concepts are de-duplicated — a concept that matches both its name and a synonym appears only once (under `"name"`).

---

## `concept_search_fulltext`

PostgreSQL full-text search against the `concept_name_tsvector` GIN-indexed sidecar column, with `ts_rank` scores exposed.

```json
{
  "query": "malignant bronchus lung",
  "domain_id": "Condition",
  "vocabulary_id": null,
  "standard_only": false,
  "include_synonyms": true,
  "min_rank": 0.0,
  "limit": 20
}
```

All parameters except `query` are optional. `limit` defaults to 20 (1..30). `min_rank` must be in `[0.0, 1.0]` and is applied server-side before returning results (useful to avoid very large result sets); set to `0.0` to disable.

`tsvector_available` in the response indicates whether the sidecar column was detected. When `false`, `results` is always `[]` and the caller should fall through to `embedding_search` or `concept_search_exact`.

**Response**:
```json
{
  "query": "malignant bronchus lung",
  "tsvector_available": true,
  "results": [
    {
      "concept_id": 4119419,
      "concept_name": "Malignant neoplasm of bronchus and lung",
      "concept_code": "363358000",
      "vocabulary_id": "SNOMED",
      "domain_id": "Condition",
      "concept_class_id": "Clinical Finding",
      "standard_concept": true,
      "invalid_reason": null,
      "match_source": "name",
      "matched_synonym": null,
      "ts_rank": 0.075991
    }
  ]
}
```

Results are sorted by `ts_rank` descending. The `ts_rank` field is only present in results from this tool (not `concept_search_exact`).

Synonym FTS is included when the `concept_synonym_name_tsvector` sidecar is also present. If the synonym sidecar is absent, synonym results are silently omitted — it is not an error.

!!! note "FTS sidecar detection is automatic"
    The tsvector sidecar columns are detected by inspecting the database schema on
    first use.  No configuration is needed — if they are present they will be used.

---

## `concept_navigate_to_standard`

Given a list of `concept_id` values, returns their standard OMOP equivalents by following `"Maps to"` relationship edges. Batch version of `concept_map_to_standard`, intended to be called after `concept_search_exact`, `concept_search_fulltext`, or `embedding_search` to resolve non-standard candidates in one round-trip.

```json
{"concept_ids": [45542442, 4119419]}
```

Supply 1 to 100 concept IDs. Results follow input order.

**Response**:
```json
{
  "status": "ok",
  "results": [
    {
      "status": "ok",
      "source_concept_id": 45542442,
      "source_concept_name": "Malignant neoplasm of bronchus and lung",
      "source_standard_concept": false,
      "standard_concepts": [
        {
          "concept_id": 4119419,
          "concept_name": "Malignant neoplasm of bronchus and lung",
          "vocabulary_id": "SNOMED",
          "domain_id": "Condition",
          "concept_class_id": "Clinical Finding",
          "relationship_id": "Maps to"
        }
      ]
    },
    {
      "status": "ok",
      "source_concept_id": 4119419,
      "source_concept_name": "Malignant neoplasm of bronchus and lung",
      "source_standard_concept": true,
      "standard_concepts": [
        {
          "concept_id": 4119419,
          "concept_name": "Malignant neoplasm of bronchus and lung",
          "vocabulary_id": "SNOMED",
          "domain_id": "Condition",
          "concept_class_id": "Clinical Finding",
          "relationship_id": "self"
        }
      ]
    }
  ]
}
```

For concepts that are already standard: `standard_concepts` contains the concept itself with `relationship_id = "self"`. For concepts with no `"Maps to"` edge: `standard_concepts` is `[]`. Unknown IDs return a `NOT_FOUND` item error and make the batch `partial`. Known IDs without a standard target have `status: no_match`.
