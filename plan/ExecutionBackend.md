# Execution Backend: Where Simulations Actually Run

Design decision for how the pipeline dispatches `simulate()` calls — locally in-process (the default today) vs. shipped to a remote worker (Globus Compute or similar HPC endpoint). Distinct from `SimulationBackend` (Cheetah vs Elegant — which SIMULATOR), which stays orthogonal. See `plan/BackendChoice.md` for the simulator-vs-simulator decision.

## Two-axis taxonomy

Every `simulate_design_full(beam, lattice, ...)` call has:

- **Simulation backend**: `cheetah` | `elegant` (which code models the physics).
- **Execution backend**: `local` (in-process) | `globus` | `slurm` | ... (where the code runs).

Both are orthogonal: an Elegant simulation can run either locally as an `elegant` subprocess or remotely as a Globus function invocation that shells out to `elegant` on the remote worker.

## Why the seam matters

The framework's end-goal (per `LongTermDesign.md`) requires "start a job on HPC, let it run for days or weeks, the LLM keeps iterating until it finds something or gives up." That doesn't necessarily mean the whole pipeline runs remotely — the SSE stream, run state, and LLM calls stay best-served from a persistent local process. The COMPUTE-heavy parts (per-iteration `simulate()`, DA scans, chromaticity corrections) are the pieces worth offloading to an HPC endpoint that can parallelize them across many workers.

Isolating the "where does this run" decision behind a stable Protocol lets us:

1. Ship the local path today with zero new dependencies.
2. Add real HPC backends (Globus Compute first, others later) as isolated commits that only touch one new file + `pyproject.toml`.
3. Test the pipeline end-to-end against a mock remote backend (a stub that just delegates locally with an artificial delay) so the "we handle remote failures gracefully" story has real regression coverage without needing a live endpoint.

## The Protocol

`src/agentic_accelerator_design/execution/base.py`:

```python
class ExecutionBackend(Protocol):
    """Where a simulate() call actually executes. Named + registered
    like SimulationBackend so callers select by string via config."""

    name: str

    def is_available(self) -> tuple[bool, str]:
        """(True, '') when this executor can accept a submission,
        else (False, reason). LocalExecutionBackend always returns True;
        a remote executor pings its endpoint here."""
        ...

    def submit(
        self,
        backend_name: str,        # 'cheetah' / 'elegant' from SimulationBackend registry
        beam: BeamInput,
        lattice: LatticeDesign,
        *,
        seed: int,
        num_particles: int,
        matched: bool = False,
    ) -> SimulationOutput:
        """Dispatch the simulate() call. Blocks until the SimulationOutput
        comes back (deserialized when the executor is remote).

        LocalExecutionBackend: delegates directly to
        get_backend(backend_name).simulate(...) — zero indirection cost.

        A future GlobusExecutionBackend: serializes (beam, lattice, seed,
        num_particles, matched) into a Globus-Compute function-invocation
        payload, awaits completion at the endpoint, deserializes the
        returned SimulationOutput (or raises MissingDependencyError /
        NotImplementedError transparently — the remote worker's exception
        surfaces at the local caller as if it were raised inline)."""
        ...
```

## Today's implementation: `LocalExecutionBackend`

The default. `submit()` is a one-line delegate to `get_backend(backend_name).simulate(...)`. `is_available()` always returns `(True, '')`. No new dependencies. Registered under name `"local"` on import.

`simulate_design_full` gains an optional `executor: ExecutionBackend | None = None` kwarg. When `None`, defaults to the module-level `LocalExecutionBackend()` instance. When set, delegates. Every server call site threads `executor=get_execution_backend(run.config.execution_backend)` alongside the existing `backend=...` + `matched=...` kwargs (via `_backend_kwargs_for_run`).

## Config: `RunConfig.execution_backend`

New field, defaults to `"local"`. Reads from `AAD_EXECUTION_BACKEND` env var. Valid values today: `"local"`. Future: `"globus"`, `"slurm"`. Unknown values fall back to `"local"` with a warning at run-config load time.

## Future: `GlobusComputeBackend` (deferred)

The commit that adds real Globus support will:

1. Add `globus-compute-sdk` to `pyproject.toml` (needs explicit user approval per `Agents.md`).
2. Create `src/agentic_accelerator_design/execution/globus.py`:
   - `GlobusComputeBackend(name="globus")`, `__init__(endpoint_id, function_registry_path)`.
   - `is_available()` pings the endpoint; caches for 60 seconds.
   - `submit()` serializes the args via `pickle` (Globus's default), invokes the registered `_remote_simulate` function on the endpoint, awaits the task result with a configurable timeout, deserializes the SimulationOutput.
3. Register the backend on import (if `globus_compute_sdk` importable) — otherwise the import is a no-op so runs on machines without Globus stay working.
4. Add a `scripts/globus_smoke_test.py` — hello world + FODO round-trip against a real endpoint.

## Non-goals (deferred)

- **Per-stage or per-run remote dispatch**: today the seam is per-`simulate()`. A future "run the WHOLE pipeline remotely" (long-running HPC job that owns its own state) would need a different Protocol (`RunBackend`?) — deferred until the per-simulate path is proven.
- **Multi-endpoint fan-out**: for now the executor is a single object per run. Parallel dispatch across N Globus endpoints (useful for the multi-candidate outer loop from `v2_llm_physics_design.md`) is a follow-up once single-endpoint works.
- **Result streaming**: `submit()` blocks until the result is complete. Progress streaming from a remote worker (a `submit_streaming()` variant) would let the SSE `optimization_iter` events flow from the remote side too — deferred.
- **Credential management**: Globus auth flows (token refresh, endpoint registration) live in `globus_compute_sdk`; the local ExecutionBackend implementation stays untouched by them.

## What "F1 done" looks like

- F1a (this commit): Protocol + LocalExecutionBackend + config + wiring + tests. No new deps.
- F1b (approval needed): `globus-compute-sdk` dep + GlobusComputeBackend + smoke test.
- F1c: warm-restart + checkpoint after N stages so a crashed / interrupted long HPC run resumes without re-running everything. Uses the artifact directory as the checkpoint store.
- F1d: cost tracking (LLM tokens per run, GPU hours per stage) surfaced as run.cost_summary — the hard cap that lets an unattended HPC run stop itself when it hits the mode's budget ceiling.
