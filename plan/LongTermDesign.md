# Long-Term Design

## Project Goal

Build an agentic AI framework for accelerator lattice design. The system should translate user design intent into validated structured artifacts, run simulation and optimization workflows, and summarize results for iterative design.

The framework's ambition is to answer the questions a working accelerator physicist would actually ask when designing a lattice, not just tune quadrupole strengths inside a fixed template. The sections below describe the minimal-demo direction we started from; the **End-Goal Direction** section that follows describes where the framework is heading.

## End-Goal Direction (2026-06-29)

What "done" looks like for this project, articulated by the user on 2026-06-29.

### Real tasks the framework must eventually handle

- **Emittance-exchange beamlines**: design dipole → quadrupole → dipole sections (chicane-like) that squeeze phase space in one dimension while it expands in another. The agent designs the section; it does not just optimize an existing one.
- **Ring designs** with non-scalar goals, for example a storage ring with a 7-bend achromat cell. The "goal" is a collection of objectives chained across stages, not a single number.
- **Linac and transport-line designs** sequenced in stages: quadrupoles first to get the beam through, sextupoles next for chromaticity, fine tuning last for emittance.
- **Periodic / no-incoming-beam mode**: many designs (ring cells, BTS transport) do not have an externally supplied incoming beam; a periodicity solver finds the matched solution where incoming and outgoing beams agree, and cells repeat. The pipeline must support this mode, not require a beam distribution.
- **Dynamic-aperture optimization**: single-particle tracking for quadrupole optics; multi-particle tracking with off-energy particles (±1%) once sextupoles enter the picture.
- **Optimization-only fast path** (near-term, low-hanging): when the user supplies an existing lattice file (e.g. an `elegant` file), skip the design stages, grey them out in the UI, and go straight to optimization.

### How the agent must think about a "design"

A lattice design is a higher-level question decomposed into a sequence (or DAG) of smaller optimization stages, each with its own minor objective. This mirrors how human physicists actually design lattices by hand: they tune one element (or a small group) at a time to hit a local sub-goal, lock in that result, then move on to the next element and the next sub-goal. The agent's job is that same decomposition and orchestration. The composition of all the minor sub-goals is what produces the overall design objective; individual optimization runs are building blocks, not the center.

- **Stages run sequentially and feed forward.** Stage N's optimized parameters become stage N+1's starting lattice. The orchestrator carries state across stages ("we tuned quads for β, now we're tuning sextupoles for chromaticity").
- **The LLM judges its own output after each stage** and decides: move on, repeat with different settings, or abandon and try a different topology.
- **Per-stage variable subsets, down to a single element.** A stage can tune a whole class of magnets (all sextupoles for chromaticity), a small group (the first 10 magnets to get the beam through), or a single element with one knob. Changing a quadrupole mostly changes β, so a sextupole stage should not be re-tuning quads. Each stage exposes the right variables for its minor objective, not all of them.
- **Minor sub-goals compose into the large objective.** Each stage's objective is a piece the human physicist would also chase one at a time (get the beam through, then match β, then cancel chromaticity, then squeeze emittance). The framework's job is to track that composition and make sure earlier sub-goals stay satisfied as later ones are pursued.
- **Some stages have no scalar objective**: "just get the beam through" or "find a periodic solution." Loss-curve language (`initial_loss`, `best_loss`) does not generalize; reporters and UI must tolerate stages with qualitative outcomes.
- **The contract between stages is the most important thing.** What each stage produces and what the next consumes (lattice + parameters + per-stage results + the running judgement) is the spine of the framework. Visualization is downstream of that contract being right.
- **The simulation checker translates natural language into observables.** After each simulation, the checker turns the free-text `goal` into measurable quantities (beam size, β, dispersion, emittance) to decide whether the requirement is met. That translation is the bridge between vague goals and per-stage quantitative objectives.

### Schema relaxation (current `ParsedRequirements` is too restrictive)

The current schema (`src/agentic_accelerator_design/models.py`) has `target: TargetTwiss | None`, `objective: str | None`, `notes: NotesBundle`, `optimization_budget: int | None` (≤ 500). The user's critique:

- The Twiss-target list is too prescriptive: periodic / ring designs have no incoming beam.
- Everything interesting falls into `notes`, so Pydantic does very little real validation.
- A 500-evaluation cap is incompatible with indefinite HPC runs.

Direction:

- **`goal` (free text)**: vague description of intent ("design a storage-ring cell with 7-bend achromat").
- **`objectives` (list, ordered, per-stage)**: quantitative things to minimize or maximize. Plural.
- **`constraints` (list)**: equality and inequality constraints. Allow **free-text constraints** alongside structured ones ("total length < 5 m" is fine as text; the validator/optimizer translates).
- **`available_elements` (list)**: element types the planner is allowed to add, with optional inventory counts and per-element bounds.
- **`stages` (list)**: ordered sub-problems, each with its own objective and variable subset. Stages may already arrive in parsed requirements (the parser may pre-decompose) or be proposed downstream.
- **Optional `beam`**: supply a distribution file, describe it in language, or request a periodic solution; the pipeline picks the right path.

The backend matters more than the frontend. Pydantic validation should do real work, not just shape `notes` blobs.

### Concrete request schema shape (2026-06-29)

**Status: shipped.** This shape is exactly what `ParsedRequirements` is today
(`src/agentic_accelerator_design/models.py`) — `goal`, `objectives`,
`constraints`, `available_elements`, and a 1-of-3 `incoming` union all exist
as described below, deliberately loose (free-text lists), with the real
validation pushed to the transformation boundary. See `plan/Progress.md` for
which other parts of this document are shipped vs. still open.

A narrower restatement of the field list the user wants for the request, tightening the wider direction above:

- **`goal`** — natural-language description of intent.
- **`constraints`** — list, mixing structured (equality / inequality / bounds) and free-text entries.
- **`objectives`** — staged, ordered list: each entry is a quantitative objective for one stage of the design.
- **`available_elements`** — list of element types (optionally with inventory counts and per-element bounds) the planner may use.
- **`incoming`** — validates exactly one of three cases:
  1. A path to a beam distribution file on disk (must `os.path.exists` before accepting).
  2. A natural-language description of the incoming beam (e.g. "β = 10 m, ...").
  3. A periodic-solution request (no incoming; the solver finds matched conditions).

  The Pydantic validator must fail the request if none of the three is present, and must not silently fall back to a default beam.

Stages are carried via the ordered `objectives` list rather than a parallel `stages` field; each objective entry owns the stage's variable subset, stopping condition, and self-judgement criteria.

### Optimization-only fast path: user-supplied simulation script

A more concrete version of the optimization-only mode mentioned above:

- The user uploads an existing simulation file or script (Cheetah Python, `elegant` deck, or similar).
- The pipeline **skips the design stages entirely** and greys them out in the UI.
- The pipeline **builds the evaluator function** from the supplied script: set variables → run the simulation → extract objective(s) from the output.
- The pipeline **emits the Xopt VOCS** for the declared variables, objectives, and constraints.
- The pipeline **starts Xopt** directly on that evaluator.

This is the most direct demonstration of the framework's value — skip planning, optimize someone's real lattice — and should be implementable well before the full multi-stage generative path.

### Runtime and budget model

- Real runs must be able to run **indefinitely**: start a job on HPC, let it run for days or weeks, the LLM keeps iterating until it finds something or gives up.
- Dev / test mode needs stopping conditions (small evaluation counts, single-stage caps). Make this a **system-level config** (env var or config object passed into the prompt context), not a hardcoded budget on the schema.
- Iteration count per design is not the interesting knob. The orchestrator decides; the mode (dev / test / prod) decides whether to cap it.

### Progress delivery modes

Optimizer iteration updates should be a configurable delivery mode, not hardcoded streaming. Different execution backends and run shapes want different cadences:

- **Streamed** — emit every iteration. Right for local runs that are medium-fast.
- **Batched (interval)** — emit on a wall-clock or iteration-count interval. Right for super-fast remote runs that would otherwise flood the UI.
- **Final-only** — emit once at the end. Right for super-slow remote runs where intermediate noise has no value.

Pick the mode from a config setting on the run / optimization spec, with a sensible default per execution backend. The streaming layer reads this setting; it does not assume per-iteration emission.

### Sparse-eval fail-fast does NOT generalize to full-lattice design

The sparse-eval pre-pass that fits single-stage tuning is not informative for full ring or long-linac designs. One quadrupole more or fewer barely moves a global metric. Multi-stage feasibility is judged stage-by-stage (did this stage's objective converge? did the beam survive?), not by a sparse global loss. The multi-stage orchestrator needs stage-level feasibility checks from the start.

### Pragmatic priority order

1. Get the end-to-end pipeline running: schema → planner → stages → executor → judge → next stage, even if rough.
2. Wire HPC so the pipeline can run unattended for hours or days.
3. Refine per-stage scope, cross-stage memory, and LLM self-judgement quality.
4. Polish (visualization, run grouping, generative topology search) comes last.

Don't over-fix any single stage before the higher-priority pieces exist.

### Explicitly out of scope (for now)

- Higher-order physics: space charge, image charges from the pipe and magnets. Deferred; focus on easier stages first.
- Optimization-attempt counters as a tuning surface. Stop fixating on "how many attempts." Plumb iteration to HPC, let the LLM decide.
- Frontend polish ahead of backend correctness.

### Experiment requests

- **Try `elegant` against the existing test prompts** once the simple-optimization path is solid. Installation is likely to be painful (hours-scale), but it exercises the optimization-only fast path against a real-world script and bridges the framework into the wider accelerator-physics tooling ecosystem.

### Collaborators and dependencies

- **Chenran** will develop benchmark tests and supply a concrete real-world use case that will unblock the next round of design decisions.
- **HPC access (Solaris @ Argonne)** is needed for honest remote-execution testing.

## Core Workflow

### Optimization Only

1. User provides an optimization problem and a fixed lattice template.
2. The agent generates a VOCS configuration and selects a compatible optimizer.
3. The execution layer launches the job locally or through distributed resources.
4. The system retrieves results, produces a report, and iterates if needed.

### Full Iterative Design

1. User provides a natural-language design prompt.
2. The requirement parser converts the prompt into a structured design request.
3. The design planner proposes constrained lattice candidates from supported templates.
4. Deterministic validators check schemas, templates, physics sanity, simulation readiness, and optimization validity.
5. The optimization builder creates an Xopt-compatible VOCS configuration.
6. The execution backend runs the optimization through Academy.
7. Results are stored as structured records plus raw artifacts.
8. The result analyzer summarizes outcomes and recommends whether to continue iteration.

## Planned Components

| Component | Responsibility |
| --- | --- |
| Requirement Parser Agent | Convert user prompts into structured design requests. |
| Design Planner Agent | Select and parameterize supported lattice templates. |
| Optimization Config Agent | Produce optimization variables, objectives, constraints, and optimizer settings. |
| Execution Agent | Submit validated run specs to local, Globus Compute, or federated execution backends. |
| Result Analyzer Agent | Summarize best results, constraint satisfaction, artifacts, and next-step recommendations. |
| Schema Validator | Ensure all agent outputs match expected Python data models. |
| Template Validator | Reject unsupported lattice templates, element types, variables, and parameter ranges. |
| Physics Sanity Validator | Catch physically nonsensical configurations before simulation. |
| Simulation Validator | Run a small evaluation before launching a full optimization job. |
| Optimization Validator | Ensure objectives, constraints, bounds, and VOCS mappings are executable. |
| Result Validator | Confirm completed runs produce complete result records and artifacts. |

## Minimal Demo Direction

- Start with a fixed registry of supported lattice templates and observables.
- Keep LLM outputs restricted to structured configuration objects.
- Implement validation, simulation construction, optimization execution, and result storage deterministically in Python.
- Use Cheetah for initial simulation workflows and Xopt for optimization configuration and execution.
- Use Academy as the orchestration layer, beginning with local execution and extending later to Globus Compute or federated resources.

## Design Constraints

- Prefer schema-first interfaces for agent outputs.
- Avoid arbitrary code generation from agents.
- Keep public APIs stable unless explicitly approved for change.
- Add dependencies only after user approval.
- Use `uv` for environment setup and package management.

## Design Ideas

1. Prompt input text box with an example prompt and a button to run the design pipeline. Also a button to stop a running design pipeline if the user realizes they would like to kill or edit the prompt, similar to the ability to cancel a prompt to an LLM after pressing enter.

2. Requirements card: a tab where you can directly edit elements. It may also be useful to have greyed-out elements that can be changed if a user wants to account for something they forgot to include in their design. There should also be a button to confirm that the requirements are correct, or to completely scrap them and restart.

3. Beamline design: a graphical illustration of the lattice with the beam. For example, a FODO design showing QF, drift, QD, and drift with measurements indicating how far apart each element is, as well as Twiss parameters at the start and end, quadrupole strengths, and other relevant information like emittance and phase space. Deferring to Chenran for deeper input on what information would be most useful here.

4. Optimization charts: an updating graph that shows Bayesian optimization in action and updates with every new iteration, along with a display of how many iterations will run and a progress bar. The current loading bar during Bayesian optimization looks good. Chenran's expertise will help confirm what else should be shown here. Possibly something more explicitly demonstrating Expected Improvement — TBD.

5. An accurate graph or illustration of the best solution after the specified number of optimization iterations.

6. Possibly keep the current Optimization Summary and Report. The one generated by the AI may be good enough as is. The notes at the bottom of the page are a nice touch and could be refined to be more helpful to users.

7. The top right of the page with a dropdown to load a past run, refresh, or start a new design is useful. However, it is unclear what the refresh button is actually doing.

8. Overall: loading indicators or a visual cue that the LLM is thinking would be helpful, especially after submitting a prompt. It is currently difficult to tell whether the site is frozen or the LLM is processing. It should feel more like interacting with Claude, where the response visibly builds as it is being generated.

## What generated-v1 had:

server.py — stdlib ThreadingHTTPServer with SSE streaming, ~658 lines
static/index.html — single 1079-line file with all CSS + JS inlined
LLM-powered requirement parser (LiteLLM parses your natural language prompt into structured JSON)
Full pipeline: Prompt → LLM parse → User confirm → Design plan → Sim build → Opt config → Bayesian loop → Report
Real-time optimization charts (Chart.js), SVG beamline diagram, eval ticker, beta profile

## What the rebuild should fix:

No stop button — pipeline couldn't be cancelled
Requirements were read-only display, not editable
No "LLM is thinking" feedback — site looked frozen during LLM calls
Refresh button was confusing (it just re-fetched the run list)
Everything jammed into one 1079-line HTML file