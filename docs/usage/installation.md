# Installation

## Install the package

```bash
pip install groundworkers
# or
uv pip install groundworkers
```

This installs both the Python library and the `groundworkers` CLI.

## Optional extras

Use extras to match the capabilities you plan to run:

| Extra | Enables |
|---|---|
| `embedding-pgvector` | pgvector embedding backend support |
| `embedding-faiss` | FAISS sidecar acceleration for embedding search |
| `duckdb` | Read-only DuckDB CDM/graph and DuckDBVSS embedding support |
| `xlsx` | XLSX source-planning input support |
| `pdf` | PDF source-planning input support |
| `docx` | DOCX source-planning input support |
| `all_source` | XLSX, PDF, and DOCX source-planning input support |
| `dev` | Test, lint, docs, and local development tooling |

Examples:

```bash
pip install "groundworkers[tui,embedding-pgvector]"
pip install "groundworkers[all_source]"
pip install "groundworkers[tui,duckdb]"
```

Choose your CDM connection and vector storage in
[Configuration](configuration.md#databases-and-vector-storage).

## Prepare an offline deployment

Install package extras and database extensions while the deployment environment
has network access. Stored-vector operations can run without a live encoder;
text-based embedding search needs access to the configured model provider.

For DuckDBVSS, install VSS using the same Python environment and operating-system
user that will run Groundworkers:

```bash
python -c "import duckdb; c = duckdb.connect(); c.install_extension('vss'); c.close()"
```

VSS extensions are specific to the DuckDB version and platform. Use the version
recorded with your prepared files. The embedding reader loads VSS when opening
the store. If the extension is missing, DuckDB may attempt a native network
installation. The Python socket guard cannot observe that native request, so
install VSS during preparation.

Loading the configuration resolves the host name of every configured database
connection, including connections Groundworkers does not use. A name that does
not resolve is tolerated, but on a closed network the lookup can wait for the
resolver timeout. Keep only the connections the site uses, or make sure each
host name resolves locally.
Budget RAM for both the vectors and HNSW index; filtered searches may use exact scans.

## Shared stack prerequisite

`groundworkers` runs against the shared OMOP stack config managed by `oa-configurator`. In a typical setup you configure:

```bash
omop-config configure groundworkers
```

That writes the `[tools.groundworkers]` section and the `[connections.*]` and `[databases.*]` entries it references. Embedding-backed capabilities need two further named entries — a `[models.*]` embedding model and a `[vector_stores.*]` store — which the setup console can create for you:

```bash
groundworkers --tui
```

Groundworkers reads only its own package section plus the named entries it references. It does not read `[tools.omop_graph]` or `[tools.omop_emb]`.

By default the runtime reads `~/.config/omop/config.toml`.

You can override that at startup with:

- `OA_CONFIG_PATH`
- `groundworkers --config-path ...`

Use separate config files for separate environments and select one with `--config-path` or `OA_CONFIG_PATH`.

## Run as an MCP service

Use stdio when the caller is spawning `groundworkers` directly:

```bash
groundworkers
```

Use `streamable-http` for a shared remote service:

```bash
groundworkers \
  --transport streamable-http \
  --host 0.0.0.0 \
  --port 8000
```

Inspect the active runtime and registered MCP surface without starting the service:

```bash
groundworkers --describe
```

## Run as a REST service

`groundworkers` also exposes a curated REST transport over the same service layer:

```bash
groundworkers \
  --transport rest \
  --host 0.0.0.0 \
  --port 8080
```

The REST routes are:

- `POST /v1/mapping/candidate-bundle`
- `POST /v1/source-planning/assisted-plan`
- `GET /healthz`

## Use as a direct Python library

```python
from groundworkers.app import build_application
from groundworkers.bootstrap import build_app_config

config = build_app_config()
app = build_application(config)

mapping = app.services.mapping
```

Build the application once at startup and reuse it. The same runtime object works for direct Python calls, MCP registration, and REST startup.

## Development install

From the repository root:

```bash
uv sync --extra dev
```
