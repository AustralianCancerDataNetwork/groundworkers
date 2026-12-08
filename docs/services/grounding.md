# ConceptGroundingService

`ConceptGroundingService` is the direct Python surface for free-text grounding policy over `GraphService`. It decides how grounding requests are constrained and which resolver tiers participate; the graph service then executes the plan against the omop-graph backend. Grounding returns ranked candidates, not an unreviewable guarantee that the first result is the correct mapping.

## Construction

`ConceptGroundingService` is wired by `build_application(...)` when `GraphService` is available.

```python
from groundworkers.app import build_application
from groundworkers.bootstrap import build_app_config

config = build_app_config()
app = build_application(config)

grounding = app.services.grounding
```

`grounding` is `None` when the omop-graph backend is not configured.

## What it is for

Use `ConceptGroundingService` when you want:

- one ranked grounding workflow for free text
- domain and vocabulary constraints applied consistently
- optional ancestry constraints via `parent_ids`
- explicit control over whether the embedding tier participates
- an explanation of which resolver tier matched

## Core method

### `ground(...)`

Runs the tiered grounding pipeline and returns:

- `results`: ranked serialized concepts with grounding scores
- `grounding_explanation`: matched tier, embedding usage, and the applied ancestry constraint

Groundworkers tries resolver tiers in this order, independent of omop-graph's ranking within a resolver's matches:

1. exact label and synonym matches
2. full-text label and synonym matches
3. embedding retrieval, when an embedding client is wired into `OmopGraphAdapter`
4. partial label and synonym matches, when the search space is already constrained enough to keep them practical

Omit `parent_ids` or pass an empty sequence to ground without an ancestry constraint. Domain and vocabulary constraints still apply. With a non-empty `parent_ids`, results must be descendants of at least one listed concept. Stored `concept_ancestor` rows with zero separation between distinct IDs count as ancestry for this check.

### Ground a coded answer

Pass `question_concept_id` to `ground()` or `async_ground()` with the answer as the query. The service checks the question's vocabulary answer list and returns the listed concepts with their own vocabulary flags. Use `grounding_explanation.answer_status` to distinguish a match from candidates returned for review. See [Ground an answer](../tools/search.md#ground-an-answer) for the statuses and lookup rules.

## Relationship to transports

The `concept_ground` MCP tool delegates to this service. If you are already in Python, prefer `app.services.grounding` over calling the tool wrapper directly.
