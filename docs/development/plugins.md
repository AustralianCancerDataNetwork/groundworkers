# Plugin architecture

For an overview and examples, start with [Plugins](../plugins.md). This guide
covers the implementation contract for plugin authors.

## What a plugin is

Groundworkers plugins are independently installed packages that add an adapter, service, and MCP surface without adding plugin-specific imports to Groundworkers. They register one ready-to-use plugin object under the `groundworkers.plugins` entry-point group.

Plugins run inside the Groundworkers process and extend it through
`groundworkers.plugins`. Context tiers control which handles the host supplies.
Operators must trust the code in any plugin they install.

```toml
[project.entry-points."groundworkers.plugins"]
my_plugin = "my_package.plugin:plugin"
```

```mermaid
flowchart LR
    subgraph PKG["my_package — a separate installed package"]
        direction TB
        CFG["Config class<br/><i>the settings this plugin needs</i>"]
        OBJ["Plugin object<br/>name &middot; config class &middot; build() &middot; register()"]
    end

    subgraph HOST["Groundworkers — the host application"]
        direction TB
        DISC["Discovery<br/><i>looks up installed plugins</i>"]
        CTX["Plugin context<br/><i>restricted or trusted</i>"]
        SRV["Shared MCP tool server"]
    end

    OBJ -.->|"found via the environment's<br/>own package listing"| DISC
    DISC -->|"reads + validates"| CFG
    CTX -->|"handed to"| OBJ
    OBJ -->|"register() adds its tools"| SRV
```

The object implements `GroundworkersPlugin`: a stable `name`, an optional `PackageConfigBase` class, `build(context, config)`, and `register(server, state)`. The plugin name and `config_cls.tool_name` must match. **Installed plugin names must be unique.**

```python
class MyPlugin:
    name = "my_plugin"
    config_cls = ExampleConfig  # or None, if this plugin needs no configuration

    def build(self, context, config):
        ...  # return a service object, or None if a prerequisite is unavailable

    def register(self, server, state):
        ...  # add this plugin's MCP tools/resources


plugin = MyPlugin()
```

## Context tiers

Every plugin starts in the **restricted** tier unless an operator lists its
`name` in `trusted_plugins` under `[tools.groundworkers]`.

| Tier | Fields supplied by the host |
|---|---|
| Restricted | `mapping_context`, `knowledge_packs`, and a scoped `resolver`. |
| Trusted | `mapping_context`, `knowledge_packs`, the full `resolver`, `cdm_database`, `cdm_engine`, `cdm_session_factory`, `cdm_vocab_engine`, `vector_store`, `embedding_backend_factory`, `embedding_model_backend_factory`, and `chat_backend_factory`. |

The scoped resolver accepts exact database, model, and vector store names
written as top-level string values in that plugin's own `[tools.<name>]`
section. A name supplied only by a package default, another section, or a
list does not grant access. For example, `database = "catalogue_db"` grants
`resolve_database("catalogue_db")` if `[databases.catalogue_db]` is configured.
An out-of-scope call raises `GroundworkersError` with a message such as
“Resource 'other_db' is outside the plugin's config. Name it in
[tools.my_plugin] or add the plugin to trusted_plugins in
[tools.groundworkers].” If the error propagates from `build()`, Groundworkers
records an issue such as `resource outside plugin config (other_db)` in
`system_status`.

Accessing a trusted-only field from a restricted context raises
`GroundworkersError`. For example, “Plugin 'my_plugin' cannot access
'cdm_engine' in a restricted context. Add the plugin to trusted_plugins in
[tools.groundworkers].” If the error propagates from `build()`, Groundworkers
records an issue such as `needs trusted_plugins (cdm_engine)` in
`system_status` and continues startup without that plugin. A trusted
optional field can be `None` when its backend is unavailable.

## Start from the use case

Reuse a host capability when it fits what the plugin needs.

| Use case | What you need | How you get it |
|---|---|---|
| Ground text or get candidate bundles | The host's mapping and grounding services | `context.mapping_context` |
| Run role-routed OMOP queries | The host's CDM session factory | `context.cdm_session_factory` (trusted) |
| Rank or filter by similarity to concepts Groundworkers already embedded | The concept embeddings Groundworkers already populated, via omop-emb | `context.vector_store` and `context.embedding_backend_factory` (trusted) |
| Ask an LLM to help decide something | The chat model Groundworkers already configured, via omop-llm | `context.chat_backend_factory` (trusted) |

**Create something this plugin owns.** Each becomes a field on its own `PackageConfigBase` — see [Package configuration](#package-configuration):

| Use case | What you need | Configuration field established | Notes | 
|---|---|---|---|
| Store its own distinct non-CDM source tables | A database connection this plugin owns and writes to | `comparator_db: Annotated[str, RefTo(CDMDatabaseConfig)] = "cdm_db"` | Same shape as a core reference, but the operator points it at a new entry when they configure the plugin |
| Vectorised *arbitrary free text or objects* for similarity search | Its own embedding model | `embedding_model_name: Annotated[str \| None, RefTo(ModelConfig)] = None` | Optional, independent of Groundworkers' own model choice |
| Store and search those vectors | Its own vector index | `vector_store_name: Annotated[str \| None, RefTo(VectorStoreConfig)] = None` | **Not existing OMOP concepts, see above** |
| Let operators tune how strict "similar enough" is | Parameter the plugin's logic requires | `min_databases_default: int = Field(default=2, ge=1)` | A plain setting, nothing to resolve |

The concept-embedding row and the free-text-embedding row look similar but are not the same decision: the first reuses a vector store Groundworkers already populated with OMOP concepts; the second stands up an independent embedding model and vector store for data that was never a concept to begin with. Reusing `context.vector_store` for the second case would put unrelated vectors in Groundworkers' own concept index.

### Mapping and vocabulary access

`PluginContext.mapping_context` is a read-only façade over the host's mapping
and grounding policy. Use it for candidate bundles, text grounding, or concept
context. `concept_shared_standard_ancestor(concept_ids, max_depth=5, concept_class_ids=None, vocabulary_ids=None, limit=10, offset=0)`
selects from complete stored ancestry with active standard targets, optional
exact catalogue constraints and explicit nearest-distance ties. Depth is
stored minimum separation (0..20), including distinct zero-distance ancestors.
Pagination affects display only. Empty constraints are invalid. Plugin callers
receive a transport-neutral dictionary with the selection, status, evidence,
constraints, and complete-set counts.

## Build and register a new plugin

`build()` receives the plugin's `PluginContext` and validated configuration.
Return `None` when a prerequisite is unavailable. Groundworkers keeps serving
its core capabilities and reports the inactive plugin.

`build()` runs during start-up, before Groundworkers serves anything, and has no
overall time limit. Keep it fast and bounded: defer slow work, and set timeouts
on network and model calls. Postgres connection attempts are limited to 20
seconds by default; set `PGCONNECT_TIMEOUT` or `connect_timeout` in the resource
URL to change this. `system_status` shows how long each plugin took to build
and, for a failed build, the type of error, such as `ConnectionTimeout`.

Trusted plugins use `context.cdm_session_factory` for role-tagged OMOP queries,
including split-vocabulary deployments. `context.cdm_engine` provides
primary-role access. Runtime PostgreSQL CDM and vocabulary sessions default to
read-only. A database the plugin resolves and opens itself follows its own
connection policy.

Declare `effect_class="read"` on every lookup tool. Undeclared plugin tools are hidden by default. Deployments that temporarily need a legacy plugin can set `allow_undeclared_plugin_tools = true` in `[tools.groundworkers]`. `system_status` reports those tools and the active policy.

For a bounded write, declare `effect_class="append"` and set `writes_to` to the plugin config field that references its database. The operator enables append tools with `allow_effect_classes = ["read", "append"]`. For PostgreSQL, use a separate schema or database and credentials with write permissions confined to the plugin's tables. Use separate setup credentials for schema creation. For SQLite, use a separate database file and restrict access to it. Host checks protect the resolved CDM, vocabulary, and vector-store destinations. Database grants and file permissions enforce the actual boundary for trusted, in-process plugin code.

Use `append_min_principal` to require `service` or `authenticated` attribution. Set `service_principal` when the deployment should attest only to its own identity. See [Append tools](tool-design.md#append-tools) for validation, transaction, and reply requirements.

Plugins may pass `toolsets=("my_toolset",)` to `server.tool()` to declare their
own toolsets. When omitted or empty during plugin registration, the server uses
`plugin:<name>`, where `<name>` is the plugin's registered name. Toolsets appear in
`--describe` and stay outside MCP tool definitions.

`register()` adds MCP tools, prompts, or resources against the state returned by `build()`. The shared MCP registration wrapper supplies the same safe error translation used by core tools. Code-defined prompts can continue to derive their arguments from the callable signature. A plugin publishing data-defined prompts can pass explicit string metadata with `PromptArgument`; this keeps dynamic pack fields out of Python closure signatures:

```python
from groundworkers.plugins import PromptArgument

server.prompt(
    "my_pack_workflow",
    title="Run my pack workflow",
    description="Start the workflow published by my pack.",
    arguments=[
        PromptArgument(
            "request",
            "The user's starting request.",
            required=False,
        )
    ],
)(handler)
```

```mermaid
sequenceDiagram
    participant Env as Installed packages
    participant GW as Groundworkers (host)
    participant P as my_package (a plugin)

    Note over Env: 1.

    GW->>Env: At startup: list every registered plugin
    Env-->>GW: my_package's plugin object

    Note over GW,P: 2.

    GW->>P: Resolve its config class into validated settings
    GW->>P: build(plugin context, those settings)
    P-->>GW: its own service object (or "not available")

    GW->>P: register(shared MCP server, that service object)
    P-->>GW: adds its own tools to the shared server

    Note over GW: 3.
```

1. The plugin's own installer registered one entry: "here is my plugin object."
2. Groundworkers' code never imports `my_package` by name. It only expects four things on the object (`name`, optional `PackageConfigBase` class, plus `build` and `register` methods, described above).
3.  The plugin's tools are now callable through the one Groundworkers server.

### Use knowledge packs in a plugin

Suppose your plugin needs a code map and a set of shape files to prepare a projection runtime. Decide which pack to use from the deployment’s configuration or the job context. Read that pack with `context.knowledge_packs.get_pack(name, layer=...)` so the plugin uses the same selected copy as the MCP tools. A standalone context may omit the reader.

Use `PackContent.slots` for the pack’s typed data. For a named map, pass its `entries` to the runtime and keep `sha256` with any provenance you record. Pass the resolved `path` of each shape preset in the order supplied. Your consumer validates the assets for its use. For example, the projection runtime checks that a shape’s registry references and map lookups resolve.

Handle a missing pack as `None`. A declared file that fails to load raises `PackSlotError`. See the [slot format and tool responses](../tools/knowledge.md#author-a-pack).

## Supported plugin API

Import the plugin contract and these host helpers from `groundworkers.plugins`:

- `build_app_config` resolves the shared stack configuration for a plugin command.
- `GroundworkersError` and `embedding_store_error` provide the host's tool error format and embedding store error translation.
- `PromptArgument` declares named string arguments for an MCP prompt.
- `Command`, `CommandPlan`, and `CommandStep` describe setup and maintenance work. They require the `groundworkers[tui]` extra.

## Package configuration

A plugin with scalar and `RefTo` fields receives a setup-console page without any Groundskeeping-aware plugin code:

```python
from typing import Annotated, ClassVar

from oa_configurator import CDMDatabaseConfig, PackageConfigBase, RefTo
from pydantic import Field


class ExampleConfig(PackageConfigBase):
    tool_name: ClassVar[str] = "my_plugin"

    database: Annotated[str, RefTo(CDMDatabaseConfig)] = "cdm_db"
    retries: int = Field(default=2, ge=1)
```

The generic workflow maps supported Pydantic scalars to Groundskeeping fields, offers existing references of the correct concrete type, and can create a new reference chain recursively through oa-configurator's public `plan_configure()` API. Candidates remain private to the Groundworkers provider; review output is redacted and persistence is revision-aware.

Schemas requiring live discovery or a conditional flow (and therefore not fitting the default configuration UX specification) may additionally implement the runtime-checkable `GroundworkersPluginConfigUI` protocol. Its `tui_workflow(operation)` method returns a custom `(ConfigWorkflowSpec, ConfigMutationService)` pair. Keep Groundskeeping in the plugin's optional TUI dependencies so headless plugin imports remain lightweight.

### Sensitive fields

`PackageConfigBase` inherits oa-configurator's `SecretSafeModel`. A plugin developer must mark every plugin-owned secret with `Sensitive()` so model representations, interactive fields, configuration views, and review diffs can redact it by schema declaration. Groundworkers does not infer sensitivity from field names.

```python
from typing import Annotated, ClassVar

from oa_configurator import PackageConfigBase
from oa_configurator.refs import Sensitive, Secret
from pydantic import Field


class ExampleConfig(PackageConfigBase):
    tool_name: ClassVar[str] = "my_plugin"
    api_token: Annotated[str | None, Sensitive()] = Field(default=None)
```

The `Secret` alias is equivalent to `Annotated[str | None, Sensitive()]`. Prefer a `RefTo` field when a plugin can reuse an existing database, model, provider, or vector-store entry. The plugin then stores only the logical reference name; sensitivity remains declared on the referenced schema, such as `ConnectionConfig.password` or `ProviderConfig.api_key`, and the generic recursive configuration workflow preserves those declarations.

This protects display and logging surfaces; it does not encrypt persisted configuration. Plugin documentation must describe the storage expectations for any secret it introduces.

## Upgrading plugins to Groundworkers 0.7

1. Require `oa-configurator>=2,<3` and `groundworkers>=0.7,<0.8` in the plugin package.
2. Import `Sensitive` and `Secret` from `oa_configurator.refs`, and load files with `load_stack_config(path)`.
3. Create CDM role engines with `omop_alchemy.config.create_cdm_engines(resolved, register_claims=False)` for read-only plugin access; use `context.cdm_session_factory` when Groundworkers provides the database.
4. Remove schema fields from SQLite database entries. For PostgreSQL CDM entries, use `cdm_schema`; vector-store database entries continue to use `schema_name`.
5. Keep accepting `context.cdm_engine` for integrations that need the primary SQLAlchemy engine. The routed factory handles vocabulary, primary, and results roles for ORM queries.
6. Treat `context.embedding_backend_factory()` as a read-only omop-emb 3.0 `EmbeddingStoreReader`. It is shared with Groundworkers tools and status; reader methods no longer accept `metric_type`, and model enumeration is `get_registered_models()`. Do not use it to register models, create tables, or write vectors. Use a plugin-owned store and explicit setup operation for plugin data.
7. Pass `context.cdm_session_factory` when constructing `OmopGraphAdapter`; Engine mode only works for colocated databases. `context.cdm_engine` is the primary-role engine and cannot query vocabulary on a split deployment.
8. Use the current public error codes: `LEGACY_REGISTRY`, `MISPLACED_REGISTRY`, `MISSING_STORAGE_TABLE`, `MODEL_REGISTRATION_CONFLICT`, and `READ_ONLY_STORE`.
9. Update `describe()` consumers for the `llm_model`, `stack`, `groundworkers`, and `app_name` keys and `cdm_schema` / `vocab_schema` names. The old `base.sql` schema/engine helpers have been removed; use oa-configurator's `physical_schema_of`, `qualified`, `supports_schemas`, and `schema_for_role` APIs.
10. Update direct `AppConfig` construction for the required `stack`, `groundworkers`, `cdm_database`, `cdm_engine`, `cdm_vocab_engine`, `cdm_session_factory`, `embedding_model`, `llm_model`, `vector_store`, and `knowledge_root` fields; prefer `build_app_config()` in plugins and tests.

## Setup steps

Plugin data preparation belongs in registered setup steps. A plugin may expose a `setup_steps` tuple of `PluginSetupStep` instances. Each step declares a stable key, operator copy, typed arguments, and a `build_plan(values, config_path)` callable that returns a `MaintenancePlan`.

The host provides the common setup-console form and review flow, passes argument values only to that run, and starts the resulting plan through the durable maintenance-run store. Logs, progress, cancellation, retry, and the Runs view are therefore shared by core operations and plugins.

Setup arguments are separate from package configuration: database/model references and policy defaults belong in configuration, while paths to an input export belong to the one-off setup run.

Long-running plugin work should be represented by commands in the plan and run out of process. The command may invoke the plugin's own setup module or console entry point; Groundworkers does not import plugin internals or reproduce their loading logic.

## Readiness verification

A plugin may implement `GroundworkersPluginReadiness.verify_readiness(state)` when operators need to distinguish valid package configuration from an initialised, usable capability.

Verification is read-only and returns a `PluginReadinessResult` containing a stable state, a summary, and `PluginReadinessField` values. Display values must never contain credentials, connection URLs, or raw exception text.

The contract is headless: it contains no Groundskeeping types. Groundworkers uses the same result for generic setup-console rendering, while a plugin may return `result.as_dict()` from its own MCP status tool. Plugins own dependency- specific checks; the host only builds current plugin state, handles unavailable configuration safely, and maps readiness states to existing Groundskeeping status, table, empty, action, and detail contracts.

## Configuration linting

A plugin may implement the runtime-checkable `GroundworkersPluginLinter` protocol when its settings need checks beyond the configuration schema. The hook is `lint_config(config) -> PluginLintReport`; it receives the plugin's validated `PackageConfigBase` instance, or `None` when the plugin has no config class. It runs without calling `build()`, so it can check configuration-dependent files or cross-field rules without constructing runtime services.

Return a report with the plugin name and zero or more `PluginLintDiagnostic` values. Each finding has a stable code, `error` / `warning` / `info` severity, concise message, and optional configuration path. Errors make `report.valid` false; warnings and informational findings do not. Keep diagnostics safe for display: do not include secret values, full connection strings, or raw exception text.

Headless consumers call `lint_plugin_config(plugin, config)`. It returns `None` when the optional protocol is not implemented. If a linter raises or returns a malformed report, Groundworkers logs a safe error summary and returns a generic error finding.

Run the installed plugin checks from the command line:

```bash
groundworkers lint-plugins --config-path /path/to/config.toml
```

The command prints a JSON report and exits with status 1 if any linter reports an error. Plugins without the optional hook appear under `skipped`; only plugins with the hook have their settings passed through their package schema and linter. It does not build the Groundworkers runtime or connect to OMOP services. This command covers plugin configuration only; prompt packs and Groundworkers knowledge packs should be validated by their owning subsystems.


## Lifecycle and diagnostics

Groundworkers discovers plugins once per application build, validates their identities, resolves their configuration, and builds their state. If multiple plugins use the same name, Groundworkers skips all of them. If MCP registration fails, Groundworkers discards the tools, prompts, and resources added during that registration.

`system_status` and `groundworkers --describe` list active plugins and short
reasons for skipped plugins. `system_status` also lists the assigned context
tier for each discovered plugin. Use the host logs for details.
