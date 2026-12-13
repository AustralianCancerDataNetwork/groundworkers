# Concept Tools

These graph-backed tools provide read-only access to OMOP concepts, hierarchy, relationships, neighborhoods, paths, and standard mappings. They are backed by `GraphService` and require the omop-graph backend. `concept_list` reads the CDM `concept` table through `VocabService` and requires the same backend.

For free-text grounding see [Resolver Tools](resolver.md). For direct lexical search with retrieval signals see [Search Tools](search.md).

---

## `concept_get`

Returns a single OMOP concept by its integer `concept_id`.

```json
{"concept_id": 4119419}
```

**Response** (success):
```json
{
  "concept_id": 4119419,
  "concept_name": "Malignant neoplasm of bronchus and lung",
  "concept_code": "363358000",
  "vocabulary_id": "SNOMED",
  "domain_id": "Condition",
  "concept_class_id": "Clinical Finding",
  "standard_concept": true,
  "valid_start_date": "2002-01-31",
  "valid_end_date": "2099-12-31",
  "invalid_reason": null
}
```

`standard_concept` is a boolean (`true`/`false`).

Returns `NOT_FOUND` if the concept ID does not exist.

---

## `concept_by_code`

Returns every concept matching a vocabulary ID and concept code pair. Shared codes can match
multiple concepts: if at least one match is valid, only valid matches are returned; if none are
valid, all matching concepts are returned.

```json
{"vocabulary_id": "SNOMED", "concept_code": "363358000"}
```

**Response**: `{"concepts": [...]}` — array of concept dicts in the same shape as `concept_get`.

---

## `concept_list`

Lists concepts by exact column filters, without a search query. Use it to enumerate a vocabulary, domain or concept class, particularly a small local vocabulary. To find a concept by meaning or name, use a search tool.

| Parameter | Default | Meaning |
|---|---|---|
| `vocabulary_ids` | null | Exact `vocabulary_id` values, 1 to 20 |
| `domain_ids` | null | `domain_id` values, 1 to 20 |
| `concept_class_ids` | null | Exact `concept_class_id` values, 1 to 20 |
| `standard_concept` | `"any"` | `"S"`, `"C"`, `"non_standard"` (neither `S` nor `C`) or `"any"` |
| `active_only` | `true` | Only concepts whose `invalid_reason` is null |
| `limit` | 100 | Rows per page, 1 to 500 |
| `offset` | 0 | Rows to skip |

At least one of `vocabulary_ids`, `domain_ids` or `concept_class_ids` is required; a call without any of them returns `INVALID_INPUT`. Several values in one list match any of them, and the filters combine with AND. Domains are matched like the search tools' `domain` filter: case and spacing are normalised against the CDM `domain` table, and an unknown domain returns `INVALID_INPUT`. An unknown vocabulary or class matches nothing and returns an empty page. `system_vocabulary_catalogue` lists the identifiers in the CDM.

```json
{"vocabulary_ids": ["CAP eCP"], "standard_concept": "non_standard", "limit": 100}
```

**Response**:

```json
{
  "concepts": [
    {
      "concept_id": 2091600002,
      "concept_name": "Specimen [CAP Lung Biomarker]",
      "domain_id": "Observation",
      "vocabulary_id": "CAP eCP",
      "concept_class_id": "CAP Header",
      "standard_concept": null,
      "concept_code": "Lung.Bmk:S:SPECIMEN",
      "invalid_reason": null
    }
  ],
  "total": 238,
  "returned": 100,
  "truncated": true,
  "next_offset": 100,
  "size_limited": false,
  "limit": 100,
  "offset": 0,
  "vocabulary_ids": ["CAP eCP"],
  "domain_ids": null,
  "concept_class_ids": null,
  "standard_concept": "non_standard",
  "active_only": true
}
```

Rows are ordered by `concept_id`. `standard_concept` and `invalid_reason` are the stored column values, with blank strings reported as null. `total` counts every concept that matches the filters, and `domain_ids` echoes the canonical domain names applied. Paging and the 64 KB (65,536 bytes) size cut work as in `concept_descendants`: when `truncated` is true, continue with `offset=next_offset` and the same filters.

---

## `concept_ancestors`

Returns stored non-self ancestors up to minimum separation `max_depth` (default 5, allowed 0..20).

```json
{"concept_id": 4119419, "max_depth": 3}
```

**Response**:
```json
{
  "concept_id": 1,
  "ancestors": [
    {"concept_id": 441484, "concept_name": "Neoplasm", "vocabulary_id": "SNOMED", "domain_id": "Condition", "standard_concept": true, "depth": 1},
    {"concept_id": 4008453, "concept_name": "Disease", "vocabulary_id": "SNOMED", "domain_id": "Condition", "standard_concept": true, "depth": 2}
  ]
}
```

---

Ancestry is read directly from the stored OMOP closure, with non-self zero-separation ancestors retained. `max_depth` accepts 0..20 and measures stored minimum separation; invalid values are rejected. The response preserves `ancestors` and reports `ancestry_source`, `distance_metric`, effective `max_depth` and `include_self=false`. `total` counts every ancestor within `max_depth` and `returned` counts the rows in the response. A response that would exceed 64 KB (65,536 bytes) drops the farthest ancestors first and sets `size_limited=true` and `selection_complete=false`; lower `max_depth` to see a complete set. A zero-distance link does not imply interchangeability. `concept_ground` and parent-scoped candidate searches count stored zero-distance links when checking `parent_ids`, including a distinct concept that OHDSI stores at level 0. Parent/child primitives expose direct graph relationships. Descendant results use the stored `concept_ancestor` table.

## `concept_descendants`

Returns descendants from the stored `concept_ancestor` table (default depth 3, range 1..10). `depth` is the stored minimum separation, not a count of graph relationship hops. Results are ordered by depth and then concept ID. Use `limit` (default 50, range 1..500) and `offset` (default 0, minimum 0) to page through the stored ancestry. `concept_class_ids` optionally filters by exact `concept_class_id` before paging; `total` counts only matching descendants. For drug concepts, filter by classes such as `["Clinical Drug"]` because greater depth does not mean greater drug specificity. Unknown class IDs are rejected.

```json
{"concept_id": 1503297, "max_depth": 3, "limit": 50, "offset": 0, "concept_class_ids": ["Clinical Drug"]}
```

**Response**:

```json
{
  "concept_id": 441484,
  "descendants": [
    {"concept_id": 441485, "depth": 1},
    {"concept_id": 441486, "depth": 1}
  ],
  "total": 12,
  "returned": 2,
  "truncated": true,
  "next_offset": 2,
  "size_limited": false,
  "limit": 50,
  "offset": 0,
  "max_depth": 2
}
```

`total` counts all matching descendants within `max_depth`. Large pages are cut to fit 64 KB (65,536 bytes), with the last rows removed first. `returned` counts the rows in the response and `size_limited` marks a page cut by size. When `truncated` is true, continue with `offset=next_offset` and the same filters. `next_offset` is null on the last page. If no row fits, narrow the request before retrying.

---

## `concept_relationships`

Returns direct relationships (edges) for one concept, grouped by direction. The default limit is 50 rows per direction (`limit` accepts 1..500). `relationship_ids` and `predicate_kinds` filter rows before limiting. The default omits METADATA relationships such as module and status bookkeeping; include them by passing `predicate_kinds: ["METADATA"]` or naming a specific relationship with `relationship_ids` (for example, `"Has Module"`). An empty `predicate_kinds` list selects no kinds. Rows sort mapping relationships first, then hierarchy, then other relationships; each group sorts by relationship and concept ID. Edges are not filtered by domain, so cross-domain attribute edges are included.

A response that would exceed 64 KB (65,536 bytes) keeps the same number of leading rows in each direction, so mapping relationships stay. It sets `size_limited=true`, and `returned` and `truncated` describe the rows sent; `direction_totals` and `relationship_counts` still count every matching row. Filter with `relationship_ids` or `predicate_kinds` to see the rest.

```json
{
  "concept_id": 1,
  "limit": 50
}
```

**Response**:
```json
{
  "concept_id": 1,
  "outbound": [
    {
      "relationship_id": "Is a",
      "predicate_kind": "HIERARCHY",
      "relationship_valid": true,
      "target_concept": {
        "concept_id": 2,
        "concept_name": "Concept 2",
        "vocabulary_id": "SNOMED",
        "domain_id": "Condition",
        "concept_code": "2",
        "concept_class_id": "Clinical Finding",
        "standard_concept": true,
        "classification_concept": false,
        "is_active": true,
        "valid_start_date": "2000-01-01",
        "valid_end_date": "2099-12-31",
        "invalid_reason": null
      }
    }
  ],
  "inbound": [
    {
      "relationship_id": "Subsumes",
      "predicate_kind": "HIERARCHY",
      "relationship_valid": true,
      "source_concept": {
        "concept_id": 3,
        "concept_name": "Concept 3",
        "vocabulary_id": "SNOMED",
        "domain_id": "Condition",
        "concept_code": "3",
        "concept_class_id": "Clinical Finding",
        "standard_concept": true,
        "classification_concept": false,
        "is_active": true,
        "valid_start_date": "2000-01-01",
        "valid_end_date": "2099-12-31",
        "invalid_reason": null
      }
    }
  ],
  "total": 2,
  "returned": 2,
  "truncated": false,
  "direction_totals": {"outbound": 1, "inbound": 1},
  "relationship_counts": {
    "outbound": {"Is a": 1},
    "inbound": {"Subsumes": 1}
  }
}
```

`relationship_counts` counts matching rows after filters and before the limit. If `truncated` is true, use these counts to choose `relationship_ids` or `predicate_kinds` for a narrower call. A selected group that still exceeds `limit` cannot be paged within this tool.

`predicate_kinds` inputs are case-insensitive; an unknown kind is rejected with the installed valid values. `METADATA` is accepted as an explicit kind.

---

## `concept_equivalency_path`

Returns the shortest path between two concepts traversing only identity (and optionally hierarchy) relationships. Use this to find cross-vocabulary equivalences — for example, confirming that an ICD-10 code maps to the same SNOMED concept as a OMOP standard concept.

```json
{
  "source_id": 45542442,
  "target_id": 4119419,
  "allow_hierarchical_traversal": false,
  "max_depth": 8
}
```

All parameters except `source_id` and `target_id` are optional.

`allow_hierarchical_traversal=false` (default): only classified IDENTITY predicates, including `Maps to`, exact equivalence and replacement links. IDENTITY excludes value mappings, brand names, ATC lateral rows, and cross-vocabulary rows that are not equivalences. `Concept poss_eq` is an ASSOCIATION predicate and is excluded.

`allow_hierarchical_traversal=true`: also allows HIERARCHY predicates (`Is a` / `Subsumes`). A path may then step up or down the ancestry chain; the connection may be at a broader level of abstraction.

**Response** (same shape as `concept_path`):
```json
{
  "source_id": 45542442,
  "target_id": 4119419,
  "found": true,
  "total": 1,
  "returned": 1,
  "size_limited": false,
  "paths": [
    {
      "length": 1,
      "steps": [
        {
          "subject_id": 45542442,
          "subject_name": "Malignant neoplasm of bronchus and lung",
          "predicate": "Maps to",
          "predicate_kind": "IDENTITY",
          "object_id": 4119419,
          "object_name": "Malignant neoplasm of bronchus and lung"
        }
      ]
    }
  ]
}
```

`max_depth` bounds the total number of edges in a path. Deprecated concepts are not used as intermediate nodes by default. Returns `{"found": false, "paths": []}` when no path exists within `max_depth`.

`total` counts all shortest paths found, and `returned` counts the paths in the reply. If a reply would exceed 64 KB (65,536 bytes), whole paths are removed from the end until it fits; the shortest paths stay first and `size_limited` is set to `true`. If no path fits, the tool returns a bounded error.

---

## `concept_path`

Finds the shortest path between two concepts across classified relationship types (HIERARCHY, IDENTITY, ATTRIBUTE, COMPOSITION, ASSOCIATION). METADATA is excluded by default.

```json
{
  "source_id": 4119419,
  "target_id": 441484,
  "max_depth": 8,
  "within_domain": true
}
```

`within_domain=true` (default) restricts traversal to edges where both endpoints share the same `domain_id`. Set `false` to allow cross-domain traversal via attribute relationships. `max_depth` bounds the total number of edges in a path, and deprecated concepts are not used as intermediate nodes by default. METADATA edges are omitted.

**Response**:
```json
{
  "source_id": 4119419,
  "target_id": 441484,
  "found": true,
  "total": 1,
  "returned": 1,
  "size_limited": false,
  "paths": [
    {
      "length": 1,
      "steps": [
        {
          "subject_id": 4119419,
          "subject_name": "Malignant neoplasm of bronchus and lung",
          "predicate": "Is a",
          "predicate_kind": "HIERARCHY",
          "object_id": 441484,
          "object_name": "Neoplasm"
        }
      ]
    }
  ]
}
```

Returns `{"found": false, "paths": []}` when no path exists within `max_depth`. When `source_id == target_id`, returns `{"found": true, "paths": [{"length": 0, "steps": []}]}`.

`total` counts all shortest paths found, and `returned` counts the paths in the reply. If a reply would exceed 64 KB (65,536 bytes), whole paths are removed from the end until it fits; the shortest paths stay first and `size_limited` is set to `true`. If no path fits, the tool returns a bounded error.

For cross-vocabulary equivalence queries, prefer `concept_equivalency_path` which restricts traversal to identity edges only.

---

## `concept_neighbors`

Returns a bounded multi-hop neighborhood around one concept.

```json
{
  "concept_id": 4119419,
  "max_depth": 2,
  "predicate_kinds": ["HIERARCHY", "ATTRIBUTE"],
  "max_nodes": 100,
  "include_edges": true
}
```

All parameters except `concept_id` are optional.

- `predicate_kinds` restricts traversal to relationship kinds; names are case-insensitive, and an unknown kind is rejected with the installed valid values. METADATA is a valid explicit kind, but is omitted by default. An empty list selects no edges.
- Edges are followed across domains (unlike `concept_path`'s `within_domain=true` default), so procedure attributes are reachable.
- `max_depth` accepts `1..4`; `max_nodes` accepts `2..500`. Values outside those ranges are rejected.
- `max_nodes` counts the starting concept. Each neighbor can include `invalid_reason` when present.
- When the response would exceed 64 KB (65,536 bytes), the tool keeps the closest neighbours by outgoing hop distance, breaking ties by concept ID. Each edge endpoint must be a retained neighbour or the starting concept. `terminated_early` is true and `terminated_reason` is `"response_size"` in this case. Request fewer nodes or set  `include_edges=false` for a smaller response.
- `neighbor_count` counts the neighbours returned. `edge_count` counts the edges found by the traversal, including those omitted from the response.

**Response**:
```json
{
  "concept_id": 4119419,
  "neighbor_count": 1,
  "edge_count": 1,
  "neighbors": [
    {
      "concept_id": 441484,
      "concept_name": "Neoplasm",
      "vocabulary_id": "SNOMED",
      "domain_id": "Condition",
      "concept_class_id": "Clinical Finding",
      "concept_code": "55342001",
      "standard_concept": true,
      "classification_concept": false,
      "is_active": true,
      "valid_start_date": "2002-01-31",
      "valid_end_date": "2099-12-31",
      "invalid_reason": null
    }
  ],
  "edges": [
    {
      "subject_id": 4119419,
      "predicate_id": "Is a",
      "predicate_kind": "HIERARCHY",
      "object_id": 441484
    }
  ],
  "terminated_early": false,
  "terminated_reason": null
}
```

Use this when you want a local relationship subgraph without committing to a single path or hierarchy-only traversal.

---

## `concept_associations`

Enumerates classified `ASSOCIATION` edges such as therapeutic links between a regimen and its component drugs, or relationships between a drug and an indication. Use it when you need to discover associated concepts from one seed, filtered by subkind and with standard flags; `concept_relationships` lists all non-METADATA edge kinds by default, and can include METADATA when requested. SNOMED defining attributes (finding and procedure sites, method, device, substance) are `ATTRIBUTE`, not `ASSOCIATION`: use `concept_neighbors` with `predicate_kinds: ["ATTRIBUTE"]` for those.

```json
{
  "concept_id": 1118084,
  "direction": "out",
  "predicate_subkinds": ["Therapeutic"],
  "active_only": true,
  "limit": 50
}
```

`direction` is `out`, `in`, or `both`. `limit` accepts `1..200`; out-of-range values are rejected. Each row nests its related concept under `target_concept` or `source_concept` using the full concept shape, plus `predicate_subkind` and `relationship_valid`.

**Response row**:

```json
{
  "relationship_id": "Has therapeutic ingredient",
  "predicate_subkind": "Therapeutic",
  "target_concept": {
    "concept_id": 2,
    "concept_name": "Target",
    "vocabulary_id": "SNOMED",
    "domain_id": "Condition",
    "concept_code": "2",
    "concept_class_id": "Clinical Finding",
    "standard_concept": true,
    "classification_concept": false,
    "is_active": true,
    "valid_start_date": "2000-01-01",
    "valid_end_date": "2099-12-31",
    "invalid_reason": null
  },
  "relationship_valid": true
}
```

## `concept_extended_inheritance`

Enumerates raw `HIERARCHY`-classified relationship edges, including single-hop taxonomic and categorical/classification links. This differs from `concept_ancestors` and `concept_descendants`, which use the OMOP transitive ancestor closure for strict ancestry.

```json
{
  "concept_id": 4119419,
  "direction": "out",
  "predicate_subkinds": ["Taxonomic - up"],
  "active_only": true,
  "limit": 50
}
```

Use the ancestor/descendant tools for the usual “what is this a kind of?” question. Use this tool when the edge-level classification graph itself matters, including cross-vocabulary or non-standard relationships. `direction` is `out`, `in`, or `both`; `limit` accepts `1..200`, and out-of-range values are rejected. Each row nests its related concept under `target_concept` or `source_concept` using the full concept shape, plus `predicate_subkind` and `relationship_valid`.

Each row has the same nested full concept shape shown for `concept_associations`.

---

## `concept_map_to_standard`

Resolves a vocabulary/code pair and reports `status`. A known code with no mapping returns `no_match`; an unknown code returns `NOT_FOUND`. The reply has three lists: `standard_concepts` contains standard `Maps to` targets; `value_concepts` contains standard `Maps to value` and `Maps to unit` targets, each with its `relationship_id`; `other_links` contains other relationships still classified as IDENTITY, each with its `relationship_id` and target concept. Value mappings, brand names, ATC lateral rows, and cross-vocabulary rows that are not equivalences are classified outside IDENTITY. Other links are not mappings. For concept IDs, use `concept_navigate_to_standard`; for the value part alone, use `concept_map_to_value`.

```json
{"vocabulary_id": "ICD10CM", "concept_code": "C34.1"}
```

**Response**:
```json
{
  "source": {"concept_id": 45542442, "vocabulary_id": "ICD10CM", "standard_concept": false, ...},
  "standard_concepts": [
    {"concept_id": 4119419, "vocabulary_id": "SNOMED", "standard_concept": true, ...}
  ],
  "value_concepts": [
    {"relationship_id": "Maps to value", "target_concept": {"concept_id": 123, "standard_concept": true, ...}},
    {"relationship_id": "Maps to unit", "target_concept": {"concept_id": 456, "standard_concept": true, ...}}
  ],
  "other_links": [
    {"relationship_id": "SNOMED - CPT4 eq", "target_concept": {"concept_id": 789, "standard_concept": true, ...}}
  ]
}
```

`standard_concepts` is empty if no `Maps to` target exists. When the source concept is already standard, it is returned as-is in `standard_concepts`; `value_concepts` and `other_links` are empty.
