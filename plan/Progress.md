# Progress

## Version 1 — Initial MVP

### What Was Built

V1 was a working end-to-end demo of the agentic accelerator design pipeline, focused on proving out the core backend stack.

**Infrastructure**
- Python package scaffold under `src/agentic_accelerator_design/`
- CLI entry point (`aad run`) using stdlib `argparse`
- Dependency management via `uv` and `pyproject.toml`

**Pipeline agents (Academy framework)**
- `RequirementsParser` — LiteLLM call to convert a natural language prompt into a structured `SimulationSpec`
- `LatticeDesigner` — selects a fixed FODO cell template from a lattice registry
- `Simulator` — runs Cheetah beam tracking to evaluate Twiss beta matching
- `Optimizer` — wraps Xopt Bayesian optimization (Expected Improvement) to tune quadrupole strengths
- `Reporter` — generates a Markdown summary report via LiteLLM

**Frontend**
- Single-file HTML page served by a stdlib `ThreadingHTTPServer`
- All HTML, CSS, and JavaScript in one monolithic file (~1079 lines)
- Basic pipeline status display; no real-time streaming

### What V1 Got Right
- Demonstrated the full agent loop from natural language → simulation → Bayesian optimization → report
- Core Pydantic models (`DesignRequest`, `SimulationSpec`, `ResultRecord`) are solid
- Cheetah + Xopt integration works end-to-end

### V1 Development Log

**2026-05-29**
- Repository seeded with high-level concept documentation for the agentic accelerator lattice design framework
- Added `AGENTS.md` for agent development guidance
- Added `plan/` folder for design notes and progress logs
- Added `plan/v1-demo.md` as the concrete MVP execution plan
- Added initial Python 3.14 project scaffold, sample fixed-FODO request, Academy agent wrappers, Cheetah/Xopt/LiteLLM integration, and unit tests

---

## Version 2 — Redesign in Progress

### Why We're Restarting

V1's frontend was a proof of concept, one large file with no streaming, no real interaction, and a server that wasn't built for async work. V2 is a proper rebuild with a cleaner architecture and a UI that actually reflects what's happening in the pipeline.

### What We're Improving

**Server**
- Replaced stdlib `ThreadingHTTPServer` with FastAPI + uvicorn
- API routes and static file serving cleanly separated
- Server-Sent Events (SSE) for real-time iteration updates streamed to the browser

**Frontend (split files)**
- `index.html` — semantic structure, no inline styles or scripts
- `style.css` — CSS custom properties, consistent design tokens, full component library
- `app.js` — state management, section/step utilities, SSE event handling

**UX Improvements**
- Stop button to cancel a running pipeline mid-run
- Editable requirements card so the user can correct parsed fields before confirming
- Always-on confirm gate for dev/test/prod runs, suppressed only under `hpc` mode (which auto-adopts the parsed requirements so unattended runs can complete). The originally-planned "auto-approve checkbox" UX was dropped mid-V2 (cb96aba/f80e78f) in favor of this always-on / mode-gated pattern.
- LLM thinking indicators so the user knows when an LLM call is in flight
- Past runs panel — scrollable table (not a dropdown) showing all previous run artifacts
- LLM-generated run names (3–5 word slugs) plus timestamps instead of bare UUIDs

**Pipeline Logic**
- Fail-fast: sparse optimization pass first — skip expensive full optimization if the design is infeasible
- Optimization step count hidden from the user (just show convergence, not iteration numbers)
- VOCS YAML validation step before running Xopt

### Current Status (as of 2026-06-10)

- `aad serve` CLI command wired up
- FastAPI server with StaticFiles mount in place
- Split frontend scaffolded: `index.html`, `style.css`, `app.js`
- Pipeline bar, past runs panel, all five content sections, and error banner in HTML
- CSS design tokens, card/button/badge components, spinner animation complete
- JavaScript state object, section/step utilities, runs table, thinking indicator wired

**Up next:** `PipelineState` class and `/api/events` SSE endpoint, then the `/api/start`, `/api/stop`, and `/api/confirm` routes.

---

## Version 3 — LLM-in-Control (in progress)

V3 is the arc that turns the pipeline from "LLM parses + narrates" into "LLM designs, evaluates, judges, iterates." Organized around milestones M1–M5 that were locked in mid-2026.

### Milestones — status

**M1 — Multi-stage orchestrator** done. `StagePlan` / `StageSpec` / `StageResult` schema, `run_stage_plan` sequential-stage driver with feed-forward tuned lattices, `StageMemory.frozen` variables carried across stages, per-stage retry loop honoring LLM judge verdicts.

**M2 — LLM writes objective functions** done. `ObjectiveProgram` (LLM- or regex-generated Python residual function) is the sole path through `evaluate_objectives`; the legacy typed-class evaluator branch was deleted. `_program_kwarg_for` always returns a covering program (swaps in the regex fallback when the LLM program misses canonical keys). Per-stage `transform_stage_typed_to_program` gives each stage its own scoped program, surfaced via the `stage_program` SSE event and persisted as `stages/<sid>/objective_program.json`.

**M3 — Elegant field exposure** partial. Done: `per_element_full` with `matrix_R_cumulative`, `twiss_scalars` (ν, ξ, α_c, U₀, damping times), ring / periodic-solution mode via `matched=1` (see `plan/BackendChoice.md`). Open: `&tracked_beam`, `&dynamic_aperture`, `&momentum_aperture`, `&frequency_map`, `&floor_coordinates`, `&save_lattice`, LLM flag inference from `ObjectiveProgram.source`.

**M4 — Objective memory** done. `./.aad-objectives/*.py` per-project library with source-hash filenames, transform prompt embeds top-K reuse examples, budget-bounded prompt inclusion.

**M5 — HPC / long-running** in progress. F1a (`ExecutionBackend` Protocol + `LocalExecutionBackend`, `RunConfig.execution_backend` seam, zero new deps) and F1b (`GlobusComputeBackend` — real dispatch to a Globus Compute endpoint, `scripts/globus_smoke_test.py`) are done; see `plan/ExecutionBackend.md`. Still open: F1c, warm-restart/checkpoint so a crashed long HPC run resumes without re-running everything, and F1d, cost tracking (LLM tokens + GPU hours per run) to give unattended runs a hard budget-stop.

**Outer-loop redesign (A2a–A2d)** done. `StageVerdict.next_action` includes `redesign_topology`; the orchestrator captures `stage_redesign_requested` and `_run_post_confirm` re-invokes the planner with the failing lattice + judge's reason, bounded by `max_plan_redesigns(config)`. Retry-attempt snapshots are now observables-agnostic (residuals dict + whatever the `SimulationOutput` populated) with a cross-attempt comparison block (best-so-far markers per residual/observable) so the planner reasons about trajectory, not just a single snapshot.

**Objective-program sandbox (H1)** done. LLM-written `ObjectiveProgram` source is rejected at AST time for imports/builtins/dunders and executed in a runtime-restricted namespace, wired through `compile_objective_program`.

### Related design docs

- [`LongTermDesign.md`](LongTermDesign.md) — the end-goal vision (rings, multi-stage, HPC, LLM-driven topology).
- [`BackendChoice.md`](BackendChoice.md) — Cheetah vs Elegant, transport vs ring, why Cheetah gets rejected for periodic runs.
- [`v1-demo.md`](v1-demo.md) — V1 MVP execution plan (historical).

### Post-M2/M3 work landed since the milestone freeze

- **Per-stage judge sees prior_attempts** — retry judge now gets a compact history of prior same-stage attempts (best_loss, verdict) so it can vote `accept` when history shows no improvement instead of burning the whole retry budget.
- **Frontend `stage_program` rendering** — per-stage ObjectiveProgram surfaces in the multi-stage accordion (rationale + expandable source), hydrated from `objective_program.json` on past-run replay.
- **Cross-backend R_16 agreement test** — three-way check (analytical ≡ Cheetah `first_order_transfer_map` ≡ Elegant `matrix_R_cumulative`) locks in numerical agreement on the R matrix now that both backends expose it.
- **E2E program-is-residual invariant** — the persisted `objective_program.source`, compiled and run on the tuned sim, reproduces BO's recorded `best_losses`; closes the loop that the code the physicist sees IS what the optimizer minimized.

### Objectives/parser unification (in progress)

A refactor to remove two remaining silent-failure modes: the parser skipping
the LLM entirely when a beam file was uploaded, and `evaluate_objectives`
quietly falling back to "minimize final β" whenever it couldn't otherwise
score the user's free-text objectives. In-code comments label the remaining
steps of this arc as commits D / F-G / H — kept here so the numbering means
the same thing in code and in this doc.

**Shipped:**
- **Unified parser** — `parse_requirements` now always calls the LLM,
  regardless of whether a beam and/or lattice file was uploaded (the old
  `_requirements_from_beam_file` bypass is gone). File-derived context
  (`build_beam_summary` / `build_lattice_summary`) is added to the prompt so
  the LLM can synthesize a goal from file content when the typed prompt is
  empty, and the `incoming` field is overlaid with the file-authoritative
  `BeamInput` afterward. Only when the LLM is genuinely unavailable does
  `_parse_step` fall back to a deterministic `ParsedRequirements` built from
  the file contexts alone (`_deterministic_requirements_from_context`) —
  CI/tests still never need network, but that's now an explicit fallback
  tier instead of the default path.
- **`objectives_templates.py`** — a deterministic keyword→Python-source
  template library for the common β/α/ξ-target objectives, byte-for-byte
  compatible with the old typed-class residual formulas. No LLM round-trip
  needed for the objectives it recognizes.
- **`render_objective_program()`** (`objectives_transform.py`) — the new
  single routing entry point for turning free-text objectives into an
  `ObjectiveProgram`: template match (deterministic) → LLM-writes-Python
  (when templates miss or a constraint token is present) → **loud refusal**.
  Replaces the old silent "nothing matched, minimize β anyway" default with
  `ObjectivesUnprocessable`, an exception naming exactly which objective
  strings couldn't be scored, so the pipeline can surface a real refusal to
  the user instead of quietly optimizing the wrong thing.
- **`extract_program_expected_keys()`** — AST walk over an `ObjectiveProgram`'s
  source that statically recovers the residual keys its `return {...}`
  statements produce, so `problem.objectives.keys()` no longer needs a typed
  class to know its own vocabulary.

**Still open (per in-code comments, not yet done):**
- **Commit D** — reporter renders target-vs-actual using the new
  `ObjectiveProgram.expected_targets` field. Today `expected_targets` is only
  plumbed to the `stage_program`/run SSE payload (`server.py`); nothing reads
  it in `reporter.py` or the frontend yet.
- **Commit F/G** — finish migrating `server.py` / `orchestrator.py` /
  `optimization.py` onto `render_objective_program`. `transform_objectives_regex`
  (server.py, two call sites) and `transform_objectives_regex_to_program`
  (optimization.py) are still live legacy call sites.
- **Commit H** — delete the now-superseded legacy transforms
  (`transform_objectives`, `transform_objectives_regex`,
  `transform_objectives_to_program`, `transform_objectives_regex_to_program`)
  once nothing calls them.

**Up next:** finish the objectives/parser unification arc above (D → F/G → H),
then F1c/F1d (HPC warm-restart + cost tracking), then the remaining M3 Elegant
surface (`&tracked_beam`, `&dynamic_aperture`, `&momentum_aperture`,
`&frequency_map`, `&floor_coordinates`, `&save_lattice`, LLM flag inference
from `ObjectiveProgram.source`). The previous "ship the vision" backlog (B
ring plumbing, A outer-loop redesign, H1 sandbox, F1 HPC seam) is now
substantially done — see the milestone entries above.
