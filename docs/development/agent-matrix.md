# Agent matrix

The agent matrix is a regression testing utility for changes to the Groundworkers MCP interface, including tool descriptions, defaults and response formats. It evaluates answer correctness, tool use and resource consumption on a fixed set of vocabulary tasks.

It is run manually and independently of CI. The scenario set is intended to identify substantial behavioural regressions rather than support model benchmarking or fine-grained performance comparisons.

## Running the matrix

Set up the development environment with `make setup` and provide a Groundworkers configuration for a released OMOP vocabulary.

Use the same configuration for the baseline and the comparison run. Server-side language model tools are included when a chat model is configured.

| Target | Requirements |
|---|---|
| `make agent-matrix-claude` | Authenticated Claude Code CLI |
| `make agent-matrix-openrouter` | `OPENROUTER_API_KEY` |
| `make agent-matrix-local API=<url> MODEL=<name>` | OpenAI-compatible endpoint with tool calling |

Specify the configuration using `CONFIG=<path>` or the `GROUNDWORKERS_CONFIG_PATH` environment variable.

The Claude and OpenRouter targets default to Claude Haiku 5.5 at medium effort and a dated Qwen3.8 27B snapshot served through `wafer/fp8` without provider fallback. Override them with `--model`, `--effort` and `--provider`. Use dated model versions and a fixed provider so the model cannot change between the baseline and the comparison run.

The local target requires an explicit endpoint and model.

### Comparing changes

Record a baseline before modifying the interface:

```sh
make agent-matrix-claude CONFIG=<path>
```

Repeat the command after applying the change. Both run sets are written to `evaluation/agent-matrix/`.

Compare the resulting directories:

```sh
.venv/bin/python -m tests.support.agent_matrix compare \
    evaluation/agent-matrix/<before> \
    evaluation/agent-matrix/<after>
```

The comparison exits with status 1 if:

- A previously passing scenario fails.
- Median tool calls per run increase by more than 10%.
- Median tokens per run increase by more than 10%.

The comparison requires complete run sets with matching models, settings, system prompts, repetition counts, advertised tools, scenarios, answer keys and vocabulary releases.

The `evaluation/` directory is not tracked by Git. Retain baseline run sets separately if they are required for subsequent comparisons.

## Evaluation design

### Scenarios

Scenarios are defined in `tests/support/agent_matrix/scenarios.yaml` and cover the Condition, Drug, Measurement, Procedure and Observation domains.

The task set includes:

- Free-text and source-code mapping.
- Hierarchy navigation and hierarchy-constrained retrieval.
- Queries without a valid or unique answer.
- Vocabulary counts.
- Concept set construction.

Approximately one-third of the scenarios are reserved for held-out evaluation (`held_out: true`). These should not be used to tune prompts, tool descriptions or other interface behaviour.

### Reference answers

Reference answers are generated at the start of each run set using direct queries against the configured vocabulary's concept, relationship and ancestor tables.

Vocabulary dependencies are checked before execution. Scenarios requiring unavailable vocabularies are excluded and reported in the command output and `summary.md`. Run sets with different scenario exclusions cannot be compared.

### Execution and scoring

Each scenario is executed three times, with a fresh Groundworkers server for each repetition. The model receives the task and returns a structured JSON answer.

A scenario passes if at least two of its three repetitions are correct.

Additional measures include:

| Measure | Description |
|---|---|
| Initial tool selection | Whether the first tool call is appropriate for the task |
| Tool failures | Rejected or failed calls |
| Error recovery | Recovery following a tool failure |
| Agreement | Consistency across repetitions |
| Set accuracy | Precision and recall for concept set tasks |
| Resource consumption | Tool calls, tokens and elapsed time |

Tuning and held-out results are reported separately.

## Output files

Each run set contains the following:

| File | Contents |
|---|---|
| `summary.md` | Aggregate and per-scenario results, failure reasons and skipped scenarios |
| `scores.csv` | Per-run scores |
| `client.json` | Model and execution settings |
| `scenarios.json` | Scenario definitions used for the run set |
| `oracle.json` | Computed reference answers |
| Per-run directories | Full transcripts, tool calls, responses and server logs |

Failed runs are retained.

Incomplete run sets can be scored independently but cannot be used in regression comparisons.

## Adding scenarios

Add an entry to `tests/support/agent_matrix/scenarios.yaml` with the following fields:

| Field | Description |
|---|---|
| `id` | Unique scenario identifier |
| `task` | User-facing vocabulary question |
| `answer` | `concept`, `set`, `boolean`, `count` or `status` |
| `held_out` | Whether the scenario is reserved for held-out evaluation |
| `oracle` | Reference answer computation |
| `expected_tools` | Optional list of appropriate initial tools |
| `distractor_tools` | Optional list of plausible but inappropriate tools |
| `requires_vocabularies` | Additional vocabulary dependencies |

Tasks should be expressed in natural user-facing language without prescribing tools or providing hints about the expected vocabulary, concept class or hierarchy level.

Vocabulary dependencies specified in the oracle are inferred automatically. Declare any additional dependencies explicitly, including target vocabularies required for mapping tasks.

Inspect and verify the computed reference answers:

```sh
.venv/bin/python -m tests.support.agent_matrix oracle
```

Changes to scenario definitions require a new baseline.

## Advanced usage

Run a subset of scenarios:

```sh
.venv/bin/python -m tests.support.agent_matrix run \
    --arm claude \
    --only chilblains-billing vitreous-is-a \
    --reps 1
```

Score an existing run set:

```sh
.venv/bin/python -m tests.support.agent_matrix score \
    evaluation/agent-matrix/<run-set>
```

| Option | Purpose |
|---|---|
| `--model` | Override the model |
| `--effort` | Override reasoning effort |
| `--provider` | Override the inference provider |
| `--jobs` | Set execution concurrency |
| `--request-timeout` | Timeout per model request |
| `--wall-timeout` | Timeout per run |

Local models default to serial execution, with a request timeout of 600 seconds and a run timeout of 1800 seconds.
