# Tool contracts

Groundworkers exposes structured errors and keeps successful tool payloads easy to compose. Tool authors can also declare server-side metadata and opt selected tools into shared reply fields.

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

`reason` is `limit` when a result limit cuts the list and `response_size` when the response budget cuts it. `total` and `next_offset` are included when known. `clamp_limit()` chooses the bounded parameter value before a query; `describe_truncation()` records a cut after the query. `response_size_truncation()` converts the result of the response trimmers.

## Tool metadata

`required_backends` names the hard dependencies a tool needs, using the names reported by `system_status`: `omop_graph`, `omop_emb` and `llm`. A capability that can run without embeddings, but uses them when available, lists only its required graph backend. A host can use these declarations to explain why a capability is unavailable or avoid offering it when a required dependency is down. `cost_class` helps operators control latency and resource use: for example, an interactive deployment can hide vocabulary-wide scans while retaining bounded lookups. The available classes are:

- `point`: a bounded lookup by identifier or code, or a single model call that does not query the vocabulary (the `domain_classify` and `text_*` tools).
- `neighbourhood`: a search or traversal bounded by a limit, depth or response budget.
- `scan`: work that grows with the vocabulary size regardless of the requested limit.
- `arbitrary`: caller-written queries; no current core tool uses this class.

`data_class` is `vocabulary-derived` when a reply is an artifact built from caller input or authored guidance: `source_plan`, `source_plan_assisted`, `mapping_evaluate_candidates`, `knowledge_catalogue` and `knowledge_pack`. Every other core tool is `vocabulary`. The `clinical-aggregate` and `clinical-record` classes are available for future tools that handle those data. `record_level_input=True` separately marks tools intended to accept whole source files that may contain data extracts; it is true for `source_plan` and `source_plan_assisted` only.

`disable_tool_classes()` filters by cost and data class when building `available_tools()`. It fails closed for tools whose selected class is undeclared. Backend requirements and record-level input are recorded for host policy and diagnostics; they do not filter availability automatically. A caller can inspect the reasons for class-based exclusions through `excluded_tool_class_reasons`.
