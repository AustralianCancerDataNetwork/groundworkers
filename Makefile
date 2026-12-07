.PHONY: setup test lint typecheck check describe inspector contract-probes contract-probes-offline
.PHONY: agent-matrix-oracle agent-matrix-local agent-matrix-claude agent-matrix-openrouter

PYTHON := .venv/bin/python3
# Empty = the server-specific lookup (OA_CONFIG_PATH, then ~/.config/omop/config.toml).
# Override per run, e.g. make describe CONFIG=config/groundworkers.example.toml
CONFIG ?=

# Mirrors the install CI performs, so a local run reproduces the pipeline exactly.
setup:
	uv sync --all-extras --dev

describe:
	$(PYTHON) -m groundworkers.server $(if $(CONFIG),--config-path $(CONFIG)) --describe

# Launch the official MCP Inspector against this checkout's stdio server.
inspector:
	MCP_INSPECTOR_SECRET_STORE=memory npm_config_cache="$${TMPDIR:-/tmp}/groundworkers-inspector-npm-cache" npx --yes @modelcontextprotocol/inspector@2.12.0 uv run --project . groundworkers

lint:
	uv run ruff check .

typecheck:
	uv run ty check src/

test:
	uv run pytest -q

# The three gates build-test.yml enforces on every pull request.
check: typecheck lint test

contract-probes:
	$(PYTHON) -m tests.support.contract_probes --suite full

contract-probes-offline:
	$(PYTHON) -m tests.support.contract_probes --suite full --no-network

agent-matrix-oracle:
	$(PYTHON) -m tests.support.agent_matrix oracle $(if $(CONFIG),--config-path "$(CONFIG)")

# A local model also needs API=<OpenAI-compatible URL> and MODEL=<served model name>.
agent-matrix-local agent-matrix-claude agent-matrix-openrouter: agent-matrix-%:
	$(PYTHON) -m tests.support.agent_matrix run --arm $* --reps 3 --score $(if $(CONFIG),--config-path "$(CONFIG)") $(if $(API),--api "$(API)") $(if $(MODEL),--model "$(MODEL)")
