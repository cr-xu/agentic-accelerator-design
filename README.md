# Agentic Accelerator Design

A Python framework and web dashboard for LLM-assisted accelerator lattice
design, simulation, and Bayesian optimization.

The current V3 pipeline turns a natural-language design request into structured
requirements, proposes or ingests a lattice, builds executable objectives,
optimizes the design, judges each stage, and produces persistent artifacts and
a report. Cheetah is the primary transport-line simulator; Elegant provides
periodic/ring solutions and cross-backend verification. Simulation calls run
locally by default and can be dispatched through Globus Compute.

## Current status

V3 is the current development line. It expands the dashboard into an
LLM-controlled, multi-stage design loop.

| Area | Status | What is available |
| --- | --- | --- |
| Multi-stage orchestration | Shipped | Sequential stages, feed-forward tuned lattices, frozen variables, judge-driven retries, and topology redesign |
| Executable objectives | Shipped | Deterministic templates or LLM-written `ObjectiveProgram` functions, per-stage programs, validation, and sandboxed execution |
| Objective memory | Shipped | Successful programs are stored under `.aad-objectives/` and reused as bounded prompt examples |
| Simulation backends | Partial | Cheetah transport tracking; Elegant transport, transfer matrices, Twiss/ring scalars, and periodic `matched=1` solutions |
| File-ingest fast path | Shipped | Elegant `.lte` lattices and openPMD HDF5, Elegant SDDS, or Cheetah-pickle beam files |
| Local/HPC execution | Partial | Local execution and per-simulation Globus Compute dispatch; restart checkpoints and cost accounting remain open |
| Dashboard and artifacts | Shipped | FastAPI, SSE progress, run modes, editable requirements, live optimization views, reports, persistence, and past-run replay |

The immediate roadmap is:

1. Finish migration to the unified objective-program path and render objective
   target-versus-actual values in reports.
2. Add long-run checkpoint/resume and LLM-token/GPU-hour budget accounting.
3. Expose more Elegant analyses: tracked beams, dynamic and momentum aperture,
   frequency maps, floor coordinates, and saved lattices.

See [`plan/Progress.md`](plan/Progress.md) for detailed milestone status and
next steps. [`plan/LongTermDesign.md`](plan/LongTermDesign.md) describes the
longer-term accelerator-physics goals.

For a local dashboard walkthrough, an offline physics check, and a guide to the saved artifacts, see the [V3 run and audit guide](plan/V3RunGuide.md).

## Quick start

### Prerequisites

- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for Python and
  dependency management
- Python 3.14, installed by `uv` below

### Install

```bash
git clone https://github.com/cr-xu/agentic-accelerator-design.git
cd agentic-accelerator-design

uv python install 3.14
uv sync --dev
cp .env.example .env
```

### Configure an LLM

The server loads `.env` when `aad serve` starts. Fill in the global settings:

```dotenv
AAD_MODEL=<provider-model-id>
AAD_PROVIDER=<provider-name>
AAD_API_KEY=<api-key>
AAD_API_BASE=https://apps.inside.anl.gov/argoapi/v1
```

`.env.example` defaults `AAD_API_BASE` to Argonne's ARGO endpoint. Replace it
with the provider-compatible API URL when using another provider. ARGO also has
the same URL as a runtime fallback when the variable is omitted.
Reporter-specific `AAD_REPORT_*` variables in `.env.example` are optional and
fall back to the global values.

For Argonne's ARGO gateway:

```dotenv
AAD_PROVIDER=argo
AAD_MODEL=<argo-model-id>
AAD_API_KEY=$USER
# Optional; this is already the repository default
AAD_API_BASE=https://apps.inside.anl.gov/argoapi/v1
```

### Run the dashboard

```bash
uv run aad serve --host localhost --port 8080 --runs-dir runs
```

Open <http://localhost:8080>. The supported CLI entry point is `aad serve`;
there is no separate headless `aad run` command in V3.

### Optional Elegant installation

The Python environment includes the SDDS reader, but not the external APS
Elegant executable. Install Elegant separately and make sure `elegant` is on
`PATH` to use either of these features:

- periodic/ring simulation, where Elegant is the primary backend;
- post-optimization verification of Cheetah transport results.

Check availability with:

```bash
command -v elegant
```

Transport optimization through Cheetah can run without Elegant, although
verification in `dev` and `hpc` modes will report that the verifier is
unavailable.

## Supported workflows

### Agentic lattice design

1. The LLM parser converts the prompt into `ParsedRequirements` with a goal,
   objectives, constraints, available elements, and incoming-beam mode.
2. The planner proposes a lattice and retries when the lattice fails schema validation or
   violates parsed structural constraints.
3. Objective text becomes an executable residual function through deterministic
   templates or an LLM. The unified renderer refuses unsupported objectives
   explicitly; the remaining legacy call sites are being migrated to it.
4. The orchestrator runs the stage plan, carrying tuned values forward and
   freezing explicitly selected variables. Automatically derived stages can revisit knobs from earlier stages.
5. A stage judge can accept, retry from a new seed, abort, or request a new
   topology. Redesign attempts are bounded by the selected run mode.
6. The server saves requirements, lattices, objective programs, stage results,
   verification output, and the final report under the run-artifact directory.

### Optimization-only file path

Upload an Elegant `.lte` lattice through the dashboard. The pipeline parses the
selected line and uses it as the starting lattice. A configured stage judge may request a redesign. The dashboard and report identify the replacement and the reason; the run keeps both designs in `redesigns.json`. A beam may be supplied as openPMD HDF5,
Elegant SDDS, or a pickled Cheetah `ParticleBeam`; beam formats are detected by
file contents rather than file extension. Users can also provide explicit VOCS
variable and objective overrides in the dashboard's advanced controls.

This path optimizes ingested `.lte` lattices. Arbitrary uploaded Cheetah Python
or simulation scripts are a future extension, not a supported input today.

### Periodic and ring design

When `ParsedRequirements.incoming` is a periodic solution, the pipeline routes
simulation to Elegant with `matched=1`. The planner receives ring-closure
guidance, and ring-native values such as tune, chromaticity, momentum compaction,
energy loss, emittance, and damping times are exposed to objective programs.
Cheetah is not used for periodic matching because it has no closed-orbit or
matched-Twiss solver.

## Runtime configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `AAD_RUN_MODE` | `dev` | `test`, `dev`, or `hpc`; `prod` is accepted as an alias for `hpc` |
| `AAD_EXECUTION_BACKEND` | `local` | Where simulations run: `local` or `globus` |
| `AAD_GLOBUS_ENDPOINT_ID` | none | Required endpoint UUID when the execution backend is `globus` |
| `AAD_GLOBUS_TASK_TIMEOUT_SECONDS` | `600` | Timeout for one Globus-submitted simulation |
| `AAD_OBJECTIVE_MEMORY_DIR` | `./.aad-objectives` | Directory containing reusable objective programs |
| `AAD_REPORT_MODEL` | global model | Optional reporter-specific model override |
| `AAD_REPORT_PROVIDER` | global provider | Optional reporter-specific provider override |
| `AAD_REPORT_API_KEY` | global key | Optional reporter-specific API-key override |
| `AAD_REPORT_API_BASE` | global base URL | Optional reporter-specific API-base override |

Run-mode behavior:

| Mode | Max optimization budget | Stage retries | Topology redesigns | Confirmation | Elegant verification |
| --- | ---: | ---: | ---: | --- | --- |
| `test` | 50 | 0 | 0 | Required | Off by default |
| `dev` | 500 | 2 | 2 | Required | On by default |
| `hpc` | 100,000 | 2 | 2 | Automatic | On by default |

The UI can change the active run mode without restarting the server. Unknown
execution-backend names fall back to `local` with a warning.

## Simulation and execution backends

Simulation and execution are independent choices:

| Axis | Options | Meaning |
| --- | --- | --- |
| Simulation backend | `cheetah`, `elegant` | Which physics engine evaluates the lattice |
| Execution backend | `local`, `globus` | Where that simulation call executes |

The current routing policy is documented in
[`plan/BackendChoice.md`](plan/BackendChoice.md). The execution abstraction,
Globus prerequisites, and deferred remote-execution work are documented in
[`plan/ExecutionBackend.md`](plan/ExecutionBackend.md).

For Globus execution, set `AAD_EXECUTION_BACKEND=globus` and
`AAD_GLOBUS_ENDPOINT_ID`. The endpoint environment must have this package and
the selected simulation backend installed. After configuring a live endpoint,
run the operator smoke test:

```bash
uv run python scripts/globus_smoke_test.py
```

Globus currently dispatches individual simulation calls and waits for each
result. Whole-pipeline remote execution, multi-endpoint fan-out, and remote SSE
streaming are not implemented yet.

## Architecture

```mermaid
flowchart TD
    UI[Web dashboard] --> API[FastAPI Run state machine]
    API --> PARSE[LLM requirements parser]
    PARSE --> PATH{Lattice source}
    PATH -->|Prompt| PLAN[LLM planner + deterministic validation]
    PATH -->|Uploaded .lte| INGEST[Lattice ingest]
    PLAN --> OBJ[ObjectiveProgram transform + sandbox]
    INGEST --> OBJ
    OBJ --> STAGES[Multi-stage orchestrator]
    STAGES --> XOPT[Xopt optimization]
    XOPT --> EXEC{Execution backend}
    EXEC -->|Local| SIM{Simulation backend}
    EXEC -->|Globus| SIM
    SIM -->|Transport| CHEETAH[Cheetah]
    SIM -->|Ring / verification| ELEGANT[Elegant]
    XOPT --> JUDGE[Stage judge]
    JUDGE -->|retry stage| STAGES
    JUDGE -->|redesign topology| PLAN
    JUDGE -->|accept| REPORT[Report + persisted artifacts]
    API -. SSE progress .-> UI
```

### Codebase map

| File or package | Responsibility |
| --- | --- |
| `server.py` | FastAPI routes, SSE events, run persistence, and the end-to-end run state machine |
| `parser.py` | Natural language plus file context to `ParsedRequirements` |
| `planner.py` | LLM lattice planning, schema validation, and explicit structural constraints |
| `models.py` | Pydantic contracts shared across pipeline stages |
| `orchestrator.py` | Sequential stage execution, memory, retries, and verdict handling |
| `optimization.py` | Xopt VOCS construction and Bayesian optimization loop |
| `objectives_transform.py` | Objective templates, LLM transformation, compilation, and routing |
| `objectives_templates.py` | Deterministic Python objective templates for common beta, alpha, and chromaticity goals |
| `objective_sandbox.py` | AST and runtime restrictions for generated objective code |
| `objective_memory.py` | Per-project library of reusable objective programs |
| `simulation.py` | Shared simulation dispatch and physics helpers |
| `simulation_backends/` | Cheetah and Elegant simulator implementations |
| `execution/` | Local and Globus execution backends |
| `ingest/` | Beam readers, Twiss extraction, and Elegant `.lte` parsing |
| `verification.py` | Cross-backend post-optimization comparison |
| `reporter.py` | LLM-backed and deterministic Markdown reporting |
| `run_config.py` | Run modes, budget caps, retry policy, verification, and backend selection |
| `static/` | Dashboard HTML, CSS, and JavaScript |
| `cli.py` | `aad serve` command |

## Development

Run the test suite and formatting checks with:

```bash
uv run pytest
uv run black --check .
uv run isort --check-only .
```

The project uses Python 3.14, `uv`, Black, isort, and pytest. Keep changes small,
add focused tests for behavior changes, and do not introduce new dependencies
without discussion.

## Planning documents

- [`plan/Progress.md`](plan/Progress.md): shipped milestones, current work, and
  immediate next steps
- [`plan/LongTermDesign.md`](plan/LongTermDesign.md): end-goal use cases,
  schema direction, and prioritization
- [`plan/BackendChoice.md`](plan/BackendChoice.md): Cheetah versus Elegant and
  transport versus periodic/ring policy
- [`plan/ExecutionBackend.md`](plan/ExecutionBackend.md): local versus Globus
  execution and remaining HPC work
- [`plan/v1-demo.md`](plan/v1-demo.md): historical V1 implementation plan
