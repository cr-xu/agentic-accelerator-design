# Agentic Accelerator Design

An Agentic AI Framework for Accelerator Lattice Design.

It utilizes the [Academy](https://github.com/academy-agents/academy) package to deploy agents across distributed and federated resources.

## Getting Started

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) — used for Python version and dependency management
- Python 3.14 (installed automatically by `uv` below)

### Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd agentic-accelerator-design

# 2. Install Python 3.14
uv python install 3.14

# 3. Install all dependencies (including dev tools)
uv sync --dev

# 4. Copy the environment file and fill in your LLM credentials
cp .env.example .env
```

Open `.env` and set at minimum:

```
AAD_MODEL=<model-id>        # e.g. claude-sonnet-4-6
AAD_PROVIDER=<provider>     # e.g. anthropic or argo
AAD_API_KEY=<your-key>
AAD_API_BASE=<api-url>      # leave blank for default Anthropic endpoint
```

For ARGO (Argonne's LLM gateway), use `AAD_PROVIDER=argo`, set `AAD_MODEL` to the ARGO model ID, and set `AAD_API_KEY=$USER`.

### Running the web dashboard

```bash
uv run aad serve --port 8080
```

Then open [http://localhost:8080](http://localhost:8080) in your browser.

### Running the CLI pipeline directly

```bash
uv run aad run
```

### Running tests and linting

```bash
uv run pytest
uv run black --check .
uv run isort --check-only .
```

---
## Long-Term Vision

The end goal of this project is for the framework to answer the questions a working accelerator physicist would actually ask when designing a lattice, not just tune quadrupole strengths inside a fixed template.

In the long run, a "design" is treated as a higher-level question decomposed into a sequence of smaller optimization stages, each tuning one element (or a small group) to a minor sub-goal before moving to the next. This mirrors how physicists actually design lattices by hand (e.g. tune quadrupoles for β first, then sextupoles for chromaticity, then fine-tune for emittance). The agent orchestrates those stages, judges each stage's output, and decides whether to move on, repeat, or try a different topology. The composition of the minor sub-goals is what produces the overall design objective; individual optimization runs are building blocks, the orchestration is the framework. The pipeline must also support designs without an incoming beam (periodic / ring cells), free-text goals and constraints, an explicit `available_elements` list, and indefinite HPC runs with dev / test / prod mode caps.

Concrete real-world tasks the framework targets include emittance-exchange beamlines, storage-ring cells (e.g. 7-bend achromat), linac and transport-line designs, and dynamic-aperture optimization. The near-term, lowest-hanging deliverable is an **optimization-only fast path**: the user uploads an existing simulation file or script, the pipeline skips design entirely, builds the evaluator from the script, emits an Xopt VOCS, and runs the optimizer. Higher-order effects (space charge, image charges) and frontend polish are deferred until the multi-stage backend is solid.

See [plan/LongTermDesign.md](plan/LongTermDesign.md) for the full end-goal direction, schema-relaxation plan, and priority order.

## Concrete Execution Plan

The first executable milestone is tracked in [plan/v1-demo.md](plan/v1-demo.md).

## Local Environment

Copy `.env.example` to `.env` and fill in the LLM settings before running the live reporter path:

```bash
cp .env.example .env
```

The CLI loads `.env` automatically for `aad run`. Reporter-specific variables are optional and fall back to the global `AAD_*` values. For ARGO, set `AAD_PROVIDER=argo`, keep the model as the ARGO model ID, and use `AAD_API_KEY=$USER`.

## Configuration Reference

Beyond the LLM settings above, these environment variables control pipeline behavior. None are in `.env.example` today (they're newer than that file) — set them in `.env` or the shell as needed.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AAD_RUN_MODE` | `dev` | `dev` / `test` / `hpc` (`prod` accepted as a back-compat alias for `hpc`). Gates verification defaults, budget caps, retry caps, and whether the pipeline runs autonomously (no confirm gate) or blocks on user input. See `src/agentic_accelerator_design/run_config.py`. |
| `AAD_EXECUTION_BACKEND` | `local` | Where `simulate()` calls actually run. `local` (in-process) is the only always-available value; `globus` dispatches to a Globus Compute endpoint (see below). Unknown values fall back to `local` with a warning. |
| `AAD_GLOBUS_ENDPOINT_ID` | — | Required when `AAD_EXECUTION_BACKEND=globus`. UUID of the Globus Compute endpoint to dispatch simulations to. |
| `AAD_GLOBUS_TASK_TIMEOUT_SECONDS` | `600` | Per-task timeout for a Globus Compute submission before `future.result()` gives up. |
| `AAD_OBJECTIVE_MEMORY_DIR` | `./.aad-objectives` | Where the M4 objective-memory library (previously-written `ObjectiveProgram` source, reused as few-shot examples) is stored. Per-project by default. |

Post-optimization Elegant cross-verification (whether a tuned lattice gets re-run through the second backend to check agreement) is controlled by `AAD_RUN_MODE` alone — it defaults on in `dev`/`hpc` and off in `test`. There is no separate verification env var; an earlier opt-in flag was retired in favor of this mode-based gate.

See `plan/ExecutionBackend.md` for the execution-backend design and `plan/BackendChoice.md` for the (separate) Cheetah-vs-Elegant simulation-backend policy — the two are orthogonal axes.

## Conceptual Workflow

### Optimization Only

1. User prompts the optimization problem, with a defined lattice template
2. Agent generates a VOCS file and select the optimizer package accordingly
3. Agent initiates the job on cluster / federated computing resource, through academy & globus compute
4. Agent retrieves the result, report, and iterate if necessary.

### Full / Iterative Design

1. User prompt
2. LLM parses the input, convert that into a Json/Yaml optimization config with
3. LLM proposes a lattice structure with
4. LLM agent generates a simulation template with the basic lattice configuration
   1. Extension
5. LLM generates a VOCS config for the inner loop optimization
6. Agent initiates the job on cluster / federated computing resource, through academy & globus compute
7. Retrieves the result, in JSON + raw data format, store locally or in a database
8. Analyze the existing result, start new configurations

## Conceptual Structure and Interfaces for Implementation

Architecture (High level)

```mermaid
flowchart TD
    A[User Design Prompt] --> B[Requirement Parser<br/>LLM → DesignRequest]
    B --> C[Design Planner<br/>LLM → LatticeCandidate]
    C --> D[Deterministic Validator<br/>Schema + physics checks]
    D --> E[Simulation Builder<br/>Cheetah → SimulationConfig]
    E --> F[Optimization Builder<br/>Xopt VOCS + evaluator]
    F --> G[Academy Execution Backend<br/>local / Globus / federated]
    G --> H[Result Analyzer<br/>metrics + plots + next step]
    H --> I[Experiment Store<br/>JSONL / SQLite / artifacts]

    D -->|invalid| C
    H -->|iterate| C
```

Execution (long-term planned)

```mermaid
flowchart LR
    A[User prompt] --> B[Parse design intent]
    B --> C[Validated DesignRequest]

    C --> D{Workflow mode}

    D -->|Optimization only| E[Select fixed lattice template]
    D -->|Agentic design| F[Design planner agent]

    F --> G[Propose candidate lattices]
    G --> H[Validate lattice candidates]
    H -->|invalid| F
    H -->|valid| I[Build simulation config]

    E --> I

    I --> J[Generate Xopt VOCS]
    J --> K[Validate optimization config]

    K --> L[Create RunSpec]

    L --> M[Academy execution backend]

    M --> N{Academy execution mode}

    N -->|Local| O[Local worker / local agent]
    N -->|Globus Compute| P[Remote endpoint worker]
    N -->|Federated resources| Q[Distributed agent workers]

    O --> R[Cheetah simulation + Xopt optimization]
    P --> R
    Q --> R

    R --> S[Optimization history and raw artifacts]
    S --> T[ResultRecord]
    T --> U[Run / artifact store]

    T --> V[Result analyzer agent]
    V --> W[Generate report]
    V --> X{Continue iteration?}

    X -->|yes| F
    X -->|no| Y[Recommended lattice / optimized settings]
```

### Codebase Map

The diagrams above are the conceptual shape; this is where that logic actually lives today, under `src/agentic_accelerator_design/`:

| File / package | Responsibility |
| --- | --- |
| `server.py` | FastAPI app, SSE event stream, all `/api/*` routes, and the `Run` state machine that drives one pipeline execution through parse → confirm → plan → stages → report. The largest file in the project — start here to trace how a request flows end to end. |
| `parser.py` | LLM-backed natural-language → `ParsedRequirements` parser. Always runs (see `plan/Progress.md`'s "Objectives/parser unification"), folding in beam/lattice file summaries when present. |
| `planner.py` | LLM-backed lattice topology planner — proposes a `LatticeDesign` from the parsed goal, skipped when the user uploads a lattice file. |
| `models.py` | Every Pydantic schema: `ParsedRequirements`, `LatticeDesign`, `StagePlan`/`StageSpec`/`StageResult`, `OptimizationProblem`, run-config types, etc. The most useful single file for understanding the data contracts between stages. |
| `orchestrator.py` | Multi-stage driver — runs one Xopt optimization per `StageSpec` in sequence, feeding tuned parameters forward, honoring per-stage LLM judge verdicts (`retry_same_stage` / `redesign_topology` / `abort`). |
| `optimization.py` | Xopt VOCS/config construction and the Bayesian-optimization run loop. |
| `objectives_transform.py` | Free-text objectives → typed BO objectives / `ObjectiveProgram`. Home of `render_objective_program()` (the current routing entry point), `ObjectivesUnprocessable`, and the legacy `transform_objectives*` functions being phased out. |
| `objectives_templates.py` | Deterministic keyword→Python-source templates for common β/α/ξ objectives — the no-LLM fast path `render_objective_program()` tries first. |
| `objective_sandbox.py` | AST-time + runtime sandboxing for LLM-written `ObjectiveProgram` source (H1). |
| `objective_memory.py` | Per-project library of previously-written objective programs, reused as few-shot examples in the objectives-transform prompt. |
| `chromaticity.py` | Analytical chromaticity (ξ) metric via line-integral over propagated Twiss. |
| `verification.py` | Cross-backend verification — re-runs a tuned lattice through the second simulation backend and compares Twiss agreement. |
| `reporter.py` | LLM-backed Markdown report generation, plus the deterministic-report fallback used on the fast path and when no LLM is configured. |
| `run_config.py` | The `RunMode` (`dev`/`test`/`hpc`) primitive and `RunConfig` — the single knob every downstream policy (verification, budgets, retries, autonomy) keys off. |
| `config.py` | LLM environment resolution (`AAD_MODEL`/`AAD_PROVIDER`/etc., with reporter-specific overrides). |
| `simulation.py` | Backend-dispatching `simulate_design` entry point plus shared physics helpers. |
| `simulation_backends/` | `SimulationBackend` protocol + registry, `cheetah.py` and `elegant.py` implementations (which physics engine — see `plan/BackendChoice.md`), `output.py` for the per-backend `SimulationOutput` containers. |
| `execution/` | `ExecutionBackend` protocol + registry, `local.py` (default, in-process) and `globus.py` (Globus Compute) — where a `simulate()` call actually runs, orthogonal to which simulator it runs (see `plan/ExecutionBackend.md`). |
| `ingest/` | File-upload readers: `beam_readers.py` (openPMD HDF5 / Elegant SDDS / Cheetah pickle), `beam_twiss.py` (Cheetah beam → `BeamInput`), `lte_parser.py` (Elegant `.lte` → `LatticeDesign`). |
| `static/` | Frontend: `index.html`, `style.css`, `app.js` (vanilla JS, no build step — SSE-driven state updates). |
| `cli.py` | `aad run` / `aad serve` entry points. |

### Minimal Usage Implementation

1. Unified LLM Agent inference interfaces with LangChain, LiteLLM
2. Stateful agent & orechestration with [Academy](https://github.com/academy-agents)
3. Generate simulation templates, validate (For demo, use simulation models built in [Cheetah](https://github.com/desy-ml/cheetah)), move on to [PALS](https://github.com/pals-project/pals) standard later
4. Generate optimization template according to [Xopt](https://github.com/xopt-org/Xopt) VOCS, validate
