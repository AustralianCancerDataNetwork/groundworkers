# Tool contracts

This page defines the common error format, structured reply fields, response size marking, tool metadata, interface conventions and surface checks used by Groundworkers. [Tool design](tool-design.md) covers how to apply them to a new tool.

## Errors

Every tool failure uses the same body. MCP returns it as a tool execution error (`isError: true`); in-process calls and REST responses keep the body fields at the top level.

```json
{
  "error": true,
  "code": "INVALID_INPUT",
  "message": "limit: Input should be less than or equal to 500",
  "retryable": false,
  "target": "limit"
}
```

`retryable` is true for `QUERY_TIMEOUT` and `BACKEND_UNAVAIL`. It is false for all other error codes. `target` and `hint` appear when the failing input and a useful correction are known.

Argument validation errors use `INVALID_INPUT`. Each message contains the field path and Pydantic's constraint text, without input dumps, type tags or documentation URLs. For example, an upper bound reads `limit: Input should be less than or equal to 500`. Multiple failures are joined with semicolons; `target` names the first. Validation errors do not include `hint` because the message states the constraint.

## Successful reply fields

A tool opts in by declaring a Pydantic `result_model` that inherits from `groundworkers.base.replies.ToolReply`. No separate flag is needed. The reply keeps the tool's payload fields at the top level.

`status` is required and is one of `ok`, `ambiguous`, `no_match` or `partial`. A model that can return `partial` declares its input-outcome lists with `item_fields = ("results",)` or the appropriate field names. Each item in those lists has a reply status or `status: error` with a known error code. Other lists can hold aggregate data without item statuses. Fit a batch reply with `fit_batch_reply`: when the size trim cuts items from the end, the batch status is set from the items still returned, and `truncation` reports the inputs cut. Add `warnings` only when there is a warning. On the MCP path, `effective_params` lists non-null defaults for arguments the caller omitted and any values the server reduced. The in-process Python path does not add omitted defaults because it cannot distinguish omitted arguments from explicitly supplied defaults. Empty `warnings`, `truncation` and `effective_params` fields are omitted; payload fields, including `null` values, are preserved.

When a result is cut, `truncation` has this shape:

```json
{
  "truncated": true,
  "reason": "limit",
  "returned": 20,
  "total": 45,
  "next_offset": 20
}
```

`reason` is `limit` when a result limit cuts the list and `response_size` when the response budget cuts it. `total` and `next_offset` can be null when unknown. `clamp_limit()` chooses the bounded parameter value before a query. `describe_truncation()` records a cut when the total exceeds the returned count or a next offset is known. `response_size_truncation()` uses the response trimmer's flag to record cuts even when pagination details are unknown.

## Response size

A tool reply must fit in 64 KB (65,536 bytes, `TOOL_RESPONSE_BUDGET_BYTES` in `groundworkers.base.results`), measured as the indented JSON text the MCP client receives. `trim_response_list()` and `trim_response_lists()` remove whole items from the end of a list until the reply fits; with several lists, a later list is cut only after the earlier ones are empty. When the reply is still too large with every list empty, they return a `QUERY_ERROR` body asking for a narrower request.

A tool with a `ToolReply` result model reports a size cut as `truncation` with `reason: response_size`.

Most tools without a `ToolReply` result model mark a size cut with a boolean `size_limited` field. It is `false` when nothing was cut and `true` when the reply was cut to fit. These tools set it:

| Tool | What is cut | Other fields set by a cut |
|---|---|---|
| `concept_ancestors` | The farthest ancestors | `selection_complete: false` |
| `concept_descendants`, `concept_list` | The last rows of the page | `returned`, `truncated`, `next_offset` |
| `concept_relationships` | The same number of trailing rows in each direction | `returned`, `truncated` |
| `concept_mapping_context` | `neighbors`, then `embedding_neighbors`, then `descendants`, then `ancestors` | A warning naming each cut list; `truncated` in a cut ancestor or descendant scope |
| `concept_path`, `concept_equivalency_path` | Whole paths from the end; the shortest paths stay first | `returned` (`total` still counts every path found) |

`concept_neighbors` marks a size cut differently: `terminated_early` is `true` and `terminated_reason` is `"response_size"`. It keeps the closest neighbours by hop distance, and each returned edge joins retained concepts.

The [concept tools](../tools/concept.md) and [mapping tools](../tools/mapping.md) pages describe each reply.

## Tool metadata

`required_backends` lists a backend if every supported mode of the tool needs it. Use the names reported by `system_status` (`omop_graph`, `omop_emb` and `llm`). For example, `embedding_search` and `embedding_search_batch` require `omop_emb` and need `omop_graph` only for `standard_only=True`.

`cost_class` covers all supported modes of a tool.

- `point`: a bounded lookup by identifier or code, or a single model call that does not query the vocabulary (the `domain_classify` and `text_*` tools).
- `neighbourhood`: a search or traversal bounded by a limit, depth or response budget.
- `scan`: a tool with a supported mode that can scan an entire vocabulary or embedding store regardless of the requested limit.
- `arbitrary`: caller-written queries; no current core tool uses this class.

`data_class` is `vocabulary-derived` when a reply is an artifact built from caller input or authored guidance: `source_plan`, `source_plan_assisted`, `mapping_evaluate_candidates`, `knowledge_catalogue` and `knowledge_pack`. Every other core tool is `vocabulary`. The `clinical-aggregate` and `clinical-record` classes are available for future tools that handle those data. `record_level_input=True` separately marks tools intended to accept whole source files that may contain data extracts; it is true for `source_plan` and `source_plan_assisted` only.

`disable_tool_classes()` filters by cost and data class when building `available_tools()`. It fails closed for tools whose selected class is undeclared. A caller can inspect the reasons for class-based exclusions through `excluded_tool_class_reasons`.

While a required backend is unavailable, the server leaves the tool out of the tool list, and a call to it returns a retryable `BACKEND_UNAVAIL` error. `system_status` lists these tools under each backend's `hidden_tools`, and names plugin tools that declare no backend requirements. Record-level input is recorded for host policy and diagnostics; it does not filter availability.

`effect_class` is `read` or `append`. Core tools default to `read`. Plugin tools need an explicit declaration. Registration derives MCP annotations from the class. The host checks the deployment effect policy during discovery and again at invocation, including direct Python calls. `writes_to` binds an append tool to a resolved plugin database. See [Append tools](tool-design.md#append-tools) for the receipt contract.

`POLICY_DENIED` indicates an effect blocked by deployment policy. `FORBIDDEN` indicates insufficient principal attestation. `CONFLICT` indicates a reused submission key or stale revision. These errors are non-retryable. A SQLite lock timeout returns retryable `QUERY_TIMEOUT`.

## Interface conventions

Core MCP tools use these interface conventions. Current exceptions are listed in the lint allowlist.

- Tool annotations and explicit output schemas are required.
- Numeric parameters declare lower and upper bounds.
- Parameters with a closed set of accepted values declare an `enum` or `const`, including within arrays.
- Vocabulary and domain parameters use `vocabulary_id` and `domain_id`.
- Where applicable, `active_only` defaults to `true` and `standard_only` to `false`.
- Result limits default to 25 for search and embedding tools and 50 for graph tools. A tool in both uses 25.
- Model selection is managed through server configuration rather than tool arguments.

The surface linter rejects new violations.

## Tool surface linting

The surface linter checks the conventions above against the reference surface: core tools on the test stack, with no plugins installed.

Run it from the repository root:

```bash
python -m tests.support.surface_lint
```

| Rule | Checks |
|---|---|
| `annotations` | MCP tool annotations |
| `output-schema` | Explicit output schemas with named reply fields |
| `bounded-numeric` | Lower and upper bounds on numeric parameters |
| `closed-set-enum` | `enum` or `const` on known closed-set parameters |
| `canonical-name` | Standard domain and vocabulary parameter names |
| `canonical-default` | Standard filtering and result limit defaults |
| `model-name` | Absence of `model_name` in tool inputs |

Existing violations are listed in `tests/support/surface_lint_allowlist.json`, and each entry needs a reason. The command exits non-zero when a new violation is not listed or a listed entry no longer occurs. The same check runs in the test suite, so CI rejects both.

The linter does not check plugin tools.

## Surface snapshot

`tests/support/agent_surface.py` records the reference surface as an MCP client receives it. It serves the reference stack in memory and stores:

- the server instructions;
- each tool's name, description, input schema, output schema and annotations;
- prompts, resources and resource templates;
- each tool's server-side toolsets;
- per-tool size metrics and a summary, including `model_visible_tool_chars`: the characters of tool names, descriptions and input schemas, which clients generally send to the model.

The committed snapshot is `tests/support/agent_surface_reference.json`. Run these from the repository root:

```bash
python -m tests.support.agent_surface --write   # regenerate the snapshot and print what changed
python -m tests.support.agent_surface --check   # compare with the snapshot and the budget
```

`--check` exits non-zero when the surface differs from the snapshot or exceeds the budget. The test suite runs the same comparison. Review the printed differences before committing a regenerated snapshot. `--live --output <file>` records the surface of the local configuration instead; it is not compared with anything.

Server-side tool metadata is not part of the MCP surface. It is pinned in `tests/support/tool_metadata_reference.json` and `tests/support/toolsets.json`, which the toolset tests compare with the registered tools. Edit them by hand when a core tool is added or its metadata changes.

### Budget

`tests/support/agent_surface_budget.json` sets two ceilings: `max_model_visible_tool_chars` for the tool surface and `max_instructions_chars` for the server instructions. To raise a ceiling, change it and append a `history` entry with the date, the measured sizes, the new ceilings and the reason for the growth.

Like the linter, the snapshot and budget cover core tools only.
