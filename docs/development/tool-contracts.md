# Tool contracts

This page defines the common error format, structured reply fields, tool metadata and interface conventions used by Groundworkers.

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

`status` is required and is one of `ok`, `ambiguous`, `no_match` or `partial`. A partial batch gives every result item its own status. Add `warnings` only when there is a warning. On the MCP path, `effective_params` lists non-null defaults for arguments the caller omitted and any values the server reduced. The in-process Python path does not add omitted defaults because it cannot distinguish omitted arguments from explicitly supplied defaults. Empty `warnings`, `truncation` and `effective_params` fields are omitted; payload fields, including `null` values, are preserved.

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

## Tool metadata

`required_backends` lists a backend if every supported mode of the tool needs it. Use the names reported by `system_status` (`omop_graph`, `omop_emb` and `llm`). For example, `embedding_search` and `embedding_search_batch` require `omop_emb` and need `omop_graph` only for `standard_only=True`.

`cost_class` covers all supported modes of a tool.

- `point`: a bounded lookup by identifier or code, or a single model call that does not query the vocabulary (the `domain_classify` and `text_*` tools).
- `neighbourhood`: a search or traversal bounded by a limit, depth or response budget.
- `scan`: a tool with a supported mode that can scan an entire vocabulary or embedding store regardless of the requested limit.
- `arbitrary`: caller-written queries; no current core tool uses this class.

`data_class` is `vocabulary-derived` when a reply is an artifact built from caller input or authored guidance: `source_plan`, `source_plan_assisted`, `mapping_evaluate_candidates`, `knowledge_catalogue` and `knowledge_pack`. Every other core tool is `vocabulary`. The `clinical-aggregate` and `clinical-record` classes are available for future tools that handle those data. `record_level_input=True` separately marks tools intended to accept whole source files that may contain data extracts; it is true for `source_plan` and `source_plan_assisted` only.

`disable_tool_classes()` filters by cost and data class when building `available_tools()`. It fails closed for tools whose selected class is undeclared. Backend requirements and record-level input are recorded for host policy and diagnostics; they do not filter availability automatically. A caller can inspect the reasons for class-based exclusions through `excluded_tool_class_reasons`.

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
