# Tool design

Design and implementation requirements for new and modified MCP tools. See [Tool contracts](tool-contracts.md) for reply schemas, error handling, metadata definitions and interface conventions.

## Choosing an interface

| Requirement | Interface |
|---|---|
| Vocabulary retrieval, mapping or traversal | Tool |
| Domain knowledge, advice or conventions | [Knowledge pack](../tools/knowledge.md) |
| Invariant or output constraint | Schema or validator in the consuming code |
| Multi-step workflow | Registry pack |
| Reference data retrieved without arguments | MCP resource |

MCP resources expose configuration, catalogues and enumerated value sets, including source-planning column roles. Where parameterised retrieval is also required, a corresponding tool can be provided, as with `knowledge_catalogue` and `knowledge://catalogue`.

Prefer extending an existing tool where the proposed functionality differs only by a parameter or mode. Tool names, descriptions and input schemas contribute to the [surface budget](tool-contracts.md#budget).

## Core and plugin tools

Tools can be implemented in the core package or registered through a separately installed plugin. Plugins extend the tool surface without modifying Groundworkers.

See [Plugin development](plugins.md#start-from-the-use-case) for the capabilities available to plugin authors.

## Implementation

Tool implementations validate arguments, invoke services and construct replies. Domain logic belongs in the service layer, independently of the MCP interface, so that it is also accessible to Python and REST callers. See [Extending Groundworkers](extending.md) for the service and adapter architecture.

Tools are read-only and stateless by default. Plugins may declare an [append tool](#append-tools) for a bounded write to an operator-approved plugin store. The host CDM, vocabulary, and vector store are read-only to tools.

Deterministic tools must not invoke language models. Model-backed tools belong to the `llm` toolset and declare the `llm` backend. They are registered only when a chat model is configured, and hidden while it is unavailable.

Exception handling is managed by the registration wrapper:

| Exception | Response |
|---|---|
| `GroundworkersError` | Associated structured error body |
| `ValueError` | `INVALID_INPUT` |
| Cancelled database query | `QUERY_TIMEOUT` |
| Other exceptions | `INTERNAL_ERROR` with a logged incident ID |

Individual tool implementations do not need to duplicate this handling.

## Registration and metadata

Register tools through `GroundworkersMCPServer.tool()`. The default MCP annotations specify read-only behaviour.

| Field | Requirements |
|---|---|
| `toolsets` | One or more `Toolset` values describing the tool's function. Plugins may define additional toolsets; the default is `plugin:<name>`. |
| `required_backends` | Backends required across all supported modes. Use `()` where there are no dependencies. |
| `cost_class` | Classification of the most expensive supported mode, irrespective of the default mode or requested result limit. |
| `data_class` | Classification of the data returned by the tool. |
| `record_level_input` | `True` for tools designed to accept whole source files that may contain data extracts. |
| `result_model` | A Pydantic model inheriting from `ToolReply`. Required for new tools. |

See [Tool contracts](tool-contracts.md) for metadata class definitions and reply fields.

## Input parameters

### Naming

Use the corresponding OMOP column names for identifiers and filters, such as `concept_id`, `vocabulary_id` and `domain_id`. Use plural forms for list parameters, such as `concept_class_ids`.

Plugin tool names and setup step keys must be prefixed with the plugin name followed by an underscore. Tool names occupy a common namespace across the core package and installed plugins.

### Filtering

Filters are strict constraints on the returned results. Apply them consistently across all retrieval channels, including embedding search and standard-mapping targets.

### Validation and bounds

Numeric parameters must declare lower and upper schema bounds. Parameters accepting a closed set of values must declare an `enum` or `const`.

Arguments outside the declared schema return `INVALID_INPUT`, with the offending parameter identified in `target`.

Where a server-side cap reduces a requested result limit:

- Apply `clamp_limit()` before executing the query.
- Report the effective limit in `effective_params`.
- Include `truncation`, with `next_offset` where the tool pages its results.

## Append tools

Declare `effect_class="append"`, `writes_to` as a database reference field in the plugin's config, and a structured reply with a receipt for each successful item. Start the description with “Records” and name the destination. The host derives the MCP annotations and checks the resolved destination against the CDM, vocabulary, and vector store. The write backend must be PostgreSQL or SQLite.

Bind each operation to a server-owned namespace. A caller can select a record and an allowed run. Resolve the record and its scope in the write transaction. PostgreSQL takes row locks at READ COMMITTED. SQLite takes the write lock before reading and waits up to five seconds for contention.

Within the transaction, resolve the target in the current scope before looking up the submission key. For a run-based tool, the run must still be open on replay. While the target is in scope, an identical replay returns the saved receipt with a `duplicate` warning, including after the revision has advanced. A different payload using the same key returns `CONFLICT`. Validate against the stored record and the operation's contract, then compare `expected_revision` with the current revision (zero for a new history). A stale revision returns `CONFLICT`. The record and receipt commit together. Use a key unique to each submission and retain it when retrying.

Return an `AppendReply` for a single write. Its receipt contains `record_id`, `revision`, `supersedes`, `duplicate`, and `principal_kind`. If a tool accepts a batch, use a schema-bounded list of at most 100 items. Each item has its own transaction and status, with a receipt for each successful item.

Record server-attested provenance and keep any caller claim separate. An authenticated subject comes from the verified transport context. Without one, the host records the configured service principal or records the call as unattested. Groundstore stores decision time and the run's target release. Plugins record their tool name and version.

Use setup for opening or closing a review run, database initialization, bulk processing, updates, deletes, and file writes. Plugin startup and readiness checks are read-only.

## Result handling

### Missing results and batch operations

| Outcome | Response |
|---|---|
| Requested identifier does not exist | `NOT_FOUND`, with a `hint` where a correction is known |
| Search returns no matches | `status: no_match` |
| Batch contains unknown or unmatched items | Individual item statuses |

An empty search result is a successful reply, not an execution error. Batch replies must account for every input item.

### Response size

Tool replies must fit within the 64 KB response budget.

Where truncation is necessary, remove complete items from the end of a list. For replies containing multiple lists, truncate in reverse order of importance. Include the truncation metadata specified in [Tool contracts](tool-contracts.md#response-size).

If no valid payload fits within the budget, return the bounded `QUERY_ERROR` body.

Use the existing response size helpers:

- `groundworkers.base.results`: `trim_response_list()`, `trim_response_lists()`, `largest_fitting_response()`.
- `groundworkers.base.replies`: `response_size_truncation()`.

## Tool descriptions

Descriptions must specify what the tool returns and the maximum value of each size parameter. They must not reference specific language models.

For tools subject to response size truncation, include a sentence beginning "When a result is cut to fit," describing the truncation metadata or how to retrieve the remaining results.

## Testing and documentation

New core tools require:

- Service unit tests using fake adapters.
- A registration test through `create_server()`.
- An updated [surface snapshot](tool-contracts.md#surface-snapshot) and metadata fixtures.
- Compliance with [surface linting](tool-contracts.md#tool-surface-linting).
- [Contract probes](contract-probes.md) for applicable interface guarantees, including response budgets, parameter bounds, input rejection and result counts.
- Documentation in `docs/tools/`.

Plugins maintain their own tests and are not included in the core surface checks. Validate plugin configuration using `groundworkers lint-plugins` (see [Configuration linting](plugins.md#configuration-linting)).
