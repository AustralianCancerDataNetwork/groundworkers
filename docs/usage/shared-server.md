# Shared servers

Groundworkers supports two shared deployment configurations:

- **Shared server:** A single Groundworkers service exposes MCP over HTTP to multiple clients.
- **Shared database:** Users run local Groundworkers instances over stdio, connected to a common vocabulary database.

## Serving MCP over HTTP

Start Groundworkers using the Streamable HTTP transport:

```bash
groundworkers --transport streamable-http --host 127.0.0.1 --port 8000
```

These parameters can also be specified as `mcp_transport`, `mcp_host` and `mcp_port` in `[tools.groundworkers]` (see [Configuration](configuration.md)).

The HTTP transport is stateless and supports load balancing across multiple Groundworkers processes without session affinity. Database connections, graph state and models persist for the lifetime of each process.

### Reverse proxy configuration

When bound to a loopback address (`127.0.0.1`, `localhost` or `::1`), the MCP SDK validates incoming `Host` and `Origin` headers. Requests with an invalid host receive a `421 Invalid Host header` response.

Configure the reverse proxy to forward requests with a local `Host` header (e.g. `127.0.0.1:8000`) rather than the public hostname.

Binding to a non-loopback address such as `0.0.0.0` disables this validation and exposes the unauthenticated server to the network. For proxied deployments, retain the loopback binding.

### REST API

The REST API is available using `groundworkers --transport rest`. It defaults to `127.0.0.1:8080`, with API endpoints under `/v1` and a health check at `/healthz`.

The REST interface supports candidate bundles and assisted source planning only. The same access control and resource management considerations apply to both HTTP transports.

## Access control

Groundworkers does not implement authentication or authorisation. All registered tools are accessible to clients that can reach the HTTP port.

Shared HTTP deployments should use a reverse proxy configured for:

- TLS termination.
- Individually revocable client credentials, such as API keys or client certificates.
- Per-user rate and request size limits where access from untrusted networks is permitted.

For append tools, proxy credentials control access at the proxy. Behind a proxy,
the built-in Groundworkers transports still use deployment-level attribution
when `service_principal` is configured. See
[Append settings](configuration.md#append-settings).

## Resource limits

The following limits apply at the Groundworkers process level.

| Resource | Limit | Scope |
|---|---|---|
| SQL statement timeout | 60 seconds; 15 seconds for normalised search | PostgreSQL only. Timed-out queries return `QUERY_TIMEOUT`. |
| Worker threads | 5 per process | Blocking tool operations, including database queries and model calls, over MCP and REST. Additional work is queued. |
| Response size | 64 KB | `concept_descendants`, `concept_ancestors`, `concept_neighbors`, `concept_relationships`, `concept_mapping_context`. Truncated responses are flagged. |
| Result counts | Tool-specific limit, depth and offset bounds | Tools returning lists. |

Statement timeouts apply to individual SQL statements rather than complete tool calls. DuckDB does not enforce a statement timeout.

Concurrency can be increased by running additional Groundworkers processes behind the reverse proxy. Each process maintains its own worker threads and database connection pools.

Groundworkers does not enforce per-user resource limits. Configure these at the reverse proxy and database levels.

## Database access

Groundworkers needs only read access to vocabulary and embedding databases at runtime.

Plugins receive the restricted context by default. Use `trusted_plugins` in
`[tools.groundworkers]` to grant a named plugin direct access to shared engines
and other host backends. Groundworkers sets `default_transaction_read_only = on`
on runtime PostgreSQL CDM and vocabulary connections for core tools and plugins
that use those connections. Plugin-owned database connections follow the
plugin's own connection policy.

The default tool policy exposes only tools declared read-only. Enabling
`allow_undeclared_plugin_tools` lets legacy plugin tools run with unknown effects,
so the server can no longer assure read-only operation. `system_status` reports
that policy. Append tools require a separate opt-in through `allow_effect_classes`.

### PostgreSQL

The recommended database role configuration for shared deployments includes:

- `SELECT` privileges on the CDM vocabulary tables and embedding schema, without write privileges.
- `default_transaction_read_only = on` as an additional safeguard.
- A role-level connection limit.
- Role-level `statement_timeout` and `idle_in_transaction_session_timeout` settings, so the limits hold for any client using the role.

Database preparation operations, including loading predicate classifications and registering embedding models, require a separate role with write privileges. Complete these operations before starting the shared service.

PostgreSQL connections respect standard libpq environment variables. To enable database server certificate verification, set the following in the Groundworkers process environment:

```bash
PGSSLMODE=verify-full
PGSSLROOTCERT=/path/to/ca-bundle.pem
```

### DuckDB

Groundworkers opens DuckDB database files in read-only mode. No additional configuration is required.

### Shared database with local servers

For deployments in which users run their own Groundworkers instances, provision individual read-only database roles. This allows connection limits, timeouts and access revocation to be managed independently for each user.

Each Groundworkers process maintains a small connection pool per database. Account for these pools and any other database clients when setting role-level connection limits.

## Tool availability

Tools are registered according to the deployment configuration and each tool's declared backend requirements. A tool is omitted from `tools/list` while any required backend is unavailable. Health is checked at startup and refreshed when clients list tools, using a 30-second cache. A plugin tool with no declared backend requirement remains available during backend outages when the deployment permits its effect.

If a client calls a tool while a required backend is unavailable, the server returns a retryable `BACKEND_UNAVAIL` error naming the backend and probe detail. A shared HTTP server can advertise recovered tools on a later `tools/list` request without restarting. `groundworkers --describe` includes tools hidden by health checks and their reasons.

Individual tools and toolsets cannot be disabled through configuration. To exclude a group of tools from a shared deployment, omit the corresponding backend or plugin.

Inspect the tools registered under a given configuration using:

```bash
groundworkers --config-path /path/to/config.toml --describe
```

## Logging

The default logging level is `INFO`. Some tools include user-supplied query text in their log messages; for example, `concept_ground` logs the first 120 characters of each query.

Log access, retention and distribution policies should account for the presence of user-supplied content.
