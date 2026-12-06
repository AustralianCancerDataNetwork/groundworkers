# Contract probes

Contract probes call the Groundworkers server over stdio MCP and check the
responses a client sees. They check response budgets, input validation, paging,
candidate ancestry, standard mappings and concurrent responsiveness.

## Run the probes

The fixture suite runs on each pull request in the PostgreSQL integration job.
For a local run, prepare the seeded PostgreSQL stack using the setup commands in
`.github/workflows/ci.yml`, then point `GROUNDWORKERS_CONFIG_PATH` at its config.

```sh
.venv/bin/python -m tests.support.contract_probes --suite fixture
```

Use a released vocabulary for the full suite. Its expected IDs come from OMOP
vocabulary v5.0 27-FEB-26. Set `GROUNDWORKERS_CONFIG_PATH` for a specific stack
or use the server's normal configuration lookup.

```sh
make contract-probes
```

Both suites accept `--only ID [ID ...]` when run through the Python module. Each
run writes `summary.md` and one JSON file per probe under
`evaluation/contract-probes/<UTC timestamp>-<suite>/`. Set `--output-dir` to
choose a different directory.

## Add a probe

Add a descriptive ID and description to `tests/support/contract_probes/fixture.yaml`
or `full.yaml` in the same directory. Give a tool name, its `args`, and the checks
the response must pass.

```yaml
- id: unknown-argument-rejected
  description: concept_get rejects and names an unknown argument.
  tool: concept_get
  args: {concept_id: 201826, vocabulary_idd: SNOMED}
  checks:
    - max_bytes: 65536
    - rejected: true
    - message_contains: vocabulary_idd
```

Use dotted paths to reach nested fields and `[]` to collect values from a list.
For example, `candidate_union[].concept_id` collects the candidate IDs.
Value checks include `equals`, `gte`, `none_equal`, and `row` for matching fields
on a particular row. Use `ids_equal`, `ids_include`, or `ids_exclude` for ID sets,
and `all_descend_from` to verify IDs against the vocabulary's ancestry table.
An `any_of` check passes when every check in at least one branch passes.

A `concurrent` probe starts a heavy tool call before making a fast call.
`fast_max_seconds` caps the fast call's time. `min_heavy_seconds` sets the minimum
duration for the heavy call to make the concurrency measurement conclusive.

Set `pending: "reason"` for a known contract failure. The probe still runs and
its failed checks appear in the report without failing the suite. A pending probe
whose checks all pass is reported as **now passing** so the flag can be removed.
Unexpected failures, runner errors and inconclusive probes give a nonzero exit code.

## Check Python network access

Run the full suite with the Python socket guard enabled:

```sh
make contract-probes-offline
```

The guard runs inside the server subprocess. It allows Unix sockets, loopback
addresses, `localhost`, and hosts explicitly allowed with `--allow-host HOST`
or `--allow-host HOST:PORT`. Addresses that an allowed name resolves to are
allowed on the same terms. A PostgreSQL server on another machine can be
allowed with its hostname and port. Blocked attempts include the socket API,
destination, and Python call stack in the summary and the per-run network JSON
file. Any blocked attempt fails the run.

This checks calls made through Python's socket module, including DNS lookups.
It does not observe native code that opens connections itself, or child
processes. The PostgreSQL driver connects through libpq, so the guard sees
Python lookups of a database host but not the database connection. In particular, DuckDB's VSS extension installer uses native
network code. Install VSS during deployment preparation.
