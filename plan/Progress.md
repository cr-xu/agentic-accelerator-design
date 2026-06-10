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
- Auto-approve checkbox to skip confirmation gates and let the pipeline run unattended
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
