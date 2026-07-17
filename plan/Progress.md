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

**M1 — Multi-stage orchestrator** ✅ done. `StagePlan` / `StageSpec` / `StageResult` schema, `run_stage_plan` sequential-stage driver with feed-forward tuned lattices, `StageMemory.frozen` variables carried across stages, per-stage retry loop honoring LLM judge verdicts.

**M2 — LLM writes objective functions** ✅ done. `ObjectiveProgram` (LLM- or regex-generated Python residual function) is the sole path through `evaluate_objectives`; the legacy typed-class evaluator branch was deleted. `_program_kwarg_for` always returns a covering program (swaps in the regex fallback when the LLM program misses canonical keys). Per-stage `transform_stage_typed_to_program` gives each stage its own scoped program, surfaced via the `stage_program` SSE event and persisted as `stages/<sid>/objective_program.json`.

**M3 — Elegant field exposure** partial. Done: `per_element_full` with `matrix_R_cumulative`, `twiss_scalars` (ν, ξ, α_c, U₀, damping times), ring / periodic-solution mode via `matched=1` (see `plan/BackendChoice.md`). Open: `&tracked_beam`, `&dynamic_aperture`, `&momentum_aperture`, `&frequency_map`, `&floor_coordinates`, `&save_lattice`, LLM flag inference from `ObjectiveProgram.source`.

**M4 — Objective memory** ✅ done. `./.aad-objectives/*.py` per-project library with source-hash filenames, transform prompt embeds top-K reuse examples, budget-bounded prompt inclusion.

**M5 — HPC / long-running** blocked. Needs approval for `globus-compute-sdk` dependency; then Globus Compute backend, endpoint config, credential handling, warm-restart from partial results, cost tracking.

### Related design docs

- [`LongTermDesign.md`](LongTermDesign.md) — the end-goal vision (rings, multi-stage, HPC, LLM-driven topology).
- [`BackendChoice.md`](BackendChoice.md) — Cheetah vs Elegant, transport vs ring, why Cheetah gets rejected for periodic runs.
- [`v1-demo.md`](v1-demo.md) — V1 MVP execution plan (historical).

### Post-M2/M3 work landed since the milestone freeze

- **Per-stage judge sees prior_attempts** — retry judge now gets a compact history of prior same-stage attempts (best_loss, verdict) so it can vote `accept` when history shows no improvement instead of burning the whole retry budget.
- **Frontend `stage_program` rendering** — per-stage ObjectiveProgram surfaces in the multi-stage accordion (rationale + expandable source), hydrated from `objective_program.json` on past-run replay.
- **Cross-backend R_16 agreement test** — three-way check (analytical ≡ Cheetah `first_order_transfer_map` ≡ Elegant `matrix_R_cumulative`) locks in numerical agreement on the R matrix now that both backends expose it.
- **E2E program-is-residual invariant** — the persisted `objective_program.source`, compiled and run on the tuned sim, reproduces BO's recorded `best_losses`; closes the loop that the code the physicist sees IS what the optimizer minimized.

**Up next (2–3 month "ship the vision" plan):** B (ring pipeline plumbing) → A (LLM designs from scratch: free-form lattice + outer-loop redesign) → H1 (objective program sandbox) → F (HPC + long-running). See conversation log for the item-by-item breakdown.
