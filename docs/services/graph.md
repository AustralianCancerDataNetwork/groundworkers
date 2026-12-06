# GraphService

`GraphService` is the direct Python surface for deterministic graph-backed concept operations. It sits above `OmopGraphAdapter` and packages the adapter's dependency-shaped primitives into caller-facing graph workflows.

## Construction

`GraphService` is wired by `build_application(...)` when the omop-graph backend is available.

```python
from groundworkers.app import build_application
from groundworkers.bootstrap import build_app_config

config = build_app_config()
app = build_application(config)

graph = app.services.graph
```

`graph` is `None` when the omop-graph backend is not configured.

## What it is for

Use `GraphService` when you want:

- deterministic concept lookup from identifiers
- hierarchy traversal with explicit depth limits
- relationship summaries and neighborhood exploration
- shortest-path and equivalency-path queries
- standard mapping from source vocabulary codes

If you need caller-facing free-text grounding policy, use `ConceptGroundingService`. If you need lexical search over the shared vocabulary tables, use `VocabService`.

## Core methods

### `get_concept(...)` and `get_concept_by_code(...)`

Return a serialized OMOP concept from a known identifier.

### `get_ancestors(...)` and `get_descendants(...)`

Read the stored `concept_ancestor` table with bounded minimum separation and serialized results. `get_descendants(...)` can also filter exact concept class IDs before paging; unpaged and paged results use the same stored rows.

### `get_edges(...)` and `get_neighbors(...)`

Expose direct relationships or a bounded multi-hop neighborhood for one concept. `get_edges(...)` filters, sorts and counts each direction, applying its limit when provided; it returns `target_concept` or `source_concept` as a full serialized concept. Mapping relationships sort first, then hierarchy, then other relationships; ties sort by relationship ID and the related concept ID. `get_neighbors(...)` returns full serialized neighbor concepts and a bounded edge list with termination metadata.

### `find_path(...)` and `find_equivalency_path(...)`

Return shortest graph paths, either across all predicate kinds or restricted to identity-driven equivalence traversal.

### `map_to_standard(...)`

Resolve a vocabulary code into `standard_concepts` (`Maps to`), `value_concepts` (`Maps to value` and `Maps to unit`) and `other_links` (other identity relationships, not mappings).

## Relationship to transports

The concept MCP tools delegate to this service. If you are already in Python, prefer `app.services.graph` over importing tool modules or calling adapter internals directly.
