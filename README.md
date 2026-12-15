# groundworkers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25237866.svg)](https://doi.org/10.5281/zenodo.25237866)

Groundworkers is the reusable, read-only capability layer for OMOP vocabulary lookup, concept mapping, source planning, and related analysis. It combines deterministic services with optional embeddings and model-assisted operations.

It does not own patient-level writes, session state, or job lifecycle. Those concerns belong to the calling application; `groundcrew` is the usual stateful orchestrator.

## Choose an interface

| Interface | Use it when |
| --- | --- |
| MCP | An agent needs discoverable tools, prompts, resources, and a shared remote runtime. |
| REST | An application needs the curated HTTP workflows for candidate bundles or assisted source planning. |
| Python | A process owns batching, evaluation, or orchestration and can run in-process. |

Start with the [documentation home](docs/index.md), or choose a path directly:

- [Concepts and capability choices](docs/concepts.md) explains retrieval, grounding, mapping, source planning, and projection.
- [Installation](docs/usage/installation.md) covers package extras and prerequisites.
- [Initial local setup](docs/from-scratch.md) walks through a fresh CDM-backed deployment.
- [Integrations](docs/usage/integrations.md) shows MCP, REST, and Python calls.
- [Configuration](docs/usage/configuration.md) explains shared-stack references and optional capabilities.
- [Upgrading from 0.6](docs/usage/upgrading-from-0.6.md) lists the 0.7 configuration and runtime changes.
- [Tools overview](docs/tools/overview.md) maps jobs to the discoverable MCP surface.

## License

Groundworkers is licensed under the [Apache License, Version 2.0](LICENSE).

## Quick start

Install the package and configure the shared OMOP stack:

```bash
pip install groundworkers
omop-config configure groundworkers
```

Inspect the active configuration and MCP surface before starting a service:

```bash
groundworkers --describe
```

Run MCP over stdio for a client that starts the process, or over Streamable HTTP for a shared service:

```bash
groundworkers
groundworkers --transport streamable-http --host 127.0.0.1 --port 8000
```

Explore the configured MCP tools, prompts, and resources interactively with the official MCP Inspector:

```bash
make inspector
```

This launches Groundworkers over stdio using the active shared OMOP configuration and opens the Inspector UI. It requires Node.js 22.19 or newer and `uv`; the first run downloads the Inspector package through `npx`.

REST is a separate, curated interface:

```bash
groundworkers --transport rest --host 127.0.0.1 --port 8080
```

## Direct Python

Build the application once and reuse it. Services are optional when their prerequisites are not configured:

```python
from groundworkers.app import build_application
from groundworkers.bootstrap import build_app_config

config = build_app_config()
app = build_application(config)

bundle = app.services.mapping.concept_candidate_bundle(
    "type 2 diabetes",
    domain="Condition",
)
```

The `mapping` service in this example requires a configured CDM database. Embedding-backed channels require an embedding model and vector store; text, domain classification, and assisted source planning require a configured chat model. Use `groundworkers --describe` to see what the current deployment exposes.

## Contract owners

Owned here

| Contract | Where it is defined | Who consumes it |
|---|---|---|
| Source-planning roles and column review pack | [Models](src/groundworkers/services/source_planning/models.py); [pack manifest](src/groundworkers/prompt_packs/groundcrew-source-column-classification/manifest.yaml) | Groundcrew and source-planning clients |
| Domain → CDM table routing | [domain-routing pack](src/groundworkers/knowledge/packs/core/domain-routing/rules.yaml) | Agents reading knowledge packs |
| Domain classifier outputs | [services/domain.py](src/groundworkers/services/domain.py) | Groundcrew's ingester and domain review pack |
| Mapping conventions | [Standard-concept guidance](src/groundworkers/knowledge/packs/core/standard-concept-preference/guidance.md), [drug guidance](src/groundworkers/knowledge/packs/core/drug-concept-granularity/guidance.md), [history-of guidance](src/groundworkers/knowledge/packs/core/history-of-event/guidance.md), [measurement guidance](src/groundworkers/knowledge/packs/core/measurement-concept-granularity/guidance.md) | Agents reading knowledge packs; guidance is advisory |
| Knowledge pack discovery and structured slots | [Knowledge tools](docs/tools/knowledge.md) | Mapping agents and plugins |
| Plugin interfaces | [plugins.py](src/groundworkers/plugins.py) | Registry and other Groundworkers plugins |
| Tool replies, errors and metadata | [Tool contracts](docs/development/tool-contracts.md); [replies.py](src/groundworkers/base/replies.py), [errors.py](src/groundworkers/base/errors.py), [toolsets.py](src/groundworkers/toolsets.py) | Groundcrew's MCP client, plugin tools, and agents |

Consumed from elsewhere

| Contract | Owner repo | How this repo conforms |
|---|---|---|
| Registry pack format | [ohdsi-prompt-registry](https://github.com/AustralianCancerDataNetwork/ohdsi-prompt-registry#contract-owners) | Pack entry point in [pyproject.toml](pyproject.toml); discovery and validation in [test_prompt_packs.py](tests/unit/test_prompt_packs.py) |

## Companion repositories

- [groundcrew](https://github.com/AustralianCancerDataNetwork/groundcrew) owns session state and orchestration.
- [omop-graph](https://australiancancerdatanetwork.github.io/omop-graph/) provides graph-backed OMOP traversal.
- [omop-emb](https://australiancancerdatanetwork.github.io/omop-emb/) provides embedding stores and indexes.

## Citation

If you use groundworkers, please cite it using the metadata in [`CITATION.cff`](CITATION.cff). GitHub's **Cite this repository** button gives the citation in APA and BibTeX formats. Releases are archived on Zenodo: [10.5281/zenodo.25237866](https://doi.org/10.5281/zenodo.25237866) refers to all versions, and each archived release also has its own DOI.
