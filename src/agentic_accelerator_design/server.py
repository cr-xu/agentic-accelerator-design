"""Web server for the Agentic Accelerator Design dashboard."""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
from starlette.types import Scope

from .chromaticity import Chromaticity, compute_chromaticity
from .config import resolve_report_llm_config
from .ingest import (
    BeamFormatError,
    BeamStatisticsError,
    LteParseError,
    cheetah_beam_to_beam_input,
    parse_lte,
    read_beam_file,
)
from .models import (
    BeamDescription,
    BeamFileReference,
    BeamInput,
    LatticeDesign,
    NotesBundle,
    OptimizationProblem,
    OptimizationResult,
    ParsedRequirements,
    PeriodicSolution,
    RetryAttempt,
    SimulationResult,
    SparseVerdict,
    StagePlan,
    StageResult,
    VerificationSummary,
    VocsOverride,
    VocsVariable,
    beam_for_pipeline,
    is_periodic_run,
)
from .objectives_transform import (
    ObjectiveProgram,
    ObjectivesUnprocessable,
    program_covers_problem,
    render_objective_program,
)
from .objectives_templates import (
    CHROMATICITY_KEYS,
    LABEL_BY_KEY,
    SCORABLE_MATCH_KEYS,
    UNIT_BY_KEY,
)
from .simulation_backends.output import SimulationOutput
from .optimization import (
    apply_parameters,
    build_optimization_problem,
    prune_nondispersive_sextupoles,
    run_optimization,
    split_budget,
    suggest_budget,
)
from .orchestrator import derive_stage_plan, run_stage_plan
from .parser import (
    build_beam_summary,
    build_lattice_summary,
    parse_requirements,
)
from .planner import design_lattice_with_constraint_retry
from .reporter import (
    build_deterministic_report,
    generate_report,
    judge_sparse_eval,
    judge_stage_result,
)
from .run_config import (
    DEFAULT_RUN_MODE,
    RunConfig,
    _VALID_MODES,
    get_current_mode,
    load_run_config_from_env,
    max_budget,
    max_plan_redesigns,
    max_stage_retries,
    set_current_mode,
)
from .simulation import augment_lattice_units, simulate_design
from .simulation_backends import get_backend
from .verification import compute_verification, plan_verification

logger = logging.getLogger(__name__)

_FRIENDLY_LABELS = {
    "goal": "Goal",
    "incoming.described.beam.particle": "Beam · Particle",
    "incoming.described.beam.energy_eV": "Beam · Energy",
    "incoming.described.beam.energy_spread": "Beam · σ_E / E",
    "incoming.described.beam.bunch_charge_C": "Beam · Bunch charge",
    "incoming.described.beam.bunch_length_m": "Beam · σ_z",
    "incoming.described.beam.emittance_x_normalized_m_rad": "Beam · ε_x norm",
    "incoming.described.beam.emittance_y_normalized_m_rad": "Beam · ε_y norm",
    "incoming.described.beam.twiss_x.beta_m": "Incoming Twiss · β_x",
    "incoming.described.beam.twiss_x.alpha": "Incoming Twiss · α_x",
    "incoming.described.beam.twiss_x.dispersion_m": "Incoming Twiss · η_x",
    "incoming.described.beam.twiss_x.dispersion_prime": "Incoming Twiss · η'_x",
    "incoming.described.beam.twiss_y.beta_m": "Incoming Twiss · β_y",
    "incoming.described.beam.twiss_y.alpha": "Incoming Twiss · α_y",
    "incoming.described.beam.twiss_y.dispersion_m": "Incoming Twiss · η_y",
    "incoming.described.beam.twiss_y.dispersion_prime": "Incoming Twiss · η'_y",
    "incoming.file.path": "Beam · File path",
    "objectives": "Objectives",
    "constraints": "Constraints",
    "available_elements": "Available elements",
    "notes.beam": "Notes · Beam",
    "notes.lattice": "Notes · Lattice",
    "notes.goal": "Notes · Goal",
}


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        label = _FRIENDLY_LABELS.get(loc, loc)
        msg = err["msg"]
        if msg == "Field required":
            parts.append(f"{label} is required")
        else:
            msg = msg.replace("Input should be", "must be").rstrip(".")
            parts.append(f"{label}: {msg}")
    return "; ".join(parts) + "."


STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agentic Accelerator Design")
app.state.runs = {}

_runs_dir: Path = Path("runs")


class Run:
    """State for a single pipeline run with SSE fan-out to many subscribers."""

    def __init__(
        self, run_id: str, loop: asyncio.AbstractEventLoop, prompt: str
    ) -> None:
        self.run_id = run_id
        self.prompt = prompt
        self._loop = loop
        self._subscribers: list[asyncio.Queue[dict | None]] = []
        self._history: list[dict] = []
        self._done = False
        self.stop_event = threading.Event()
        # Deterministic per-run seed: distinct across runs, reproducible within
        # a run. Cross-host reproducibility is not promised.
        self.seed: int = int.from_bytes(
            hashlib.sha256(run_id.encode()).digest()[:4], "big"
        )
        self.parsed_requirements: ParsedRequirements | None = None
        self.confirmed_requirements: ParsedRequirements | None = None
        self.lattice_design: LatticeDesign | None = None
        self.simulation_result: SimulationResult | None = None
        self.optimization_problem: OptimizationProblem | None = None
        self.optimization_result: OptimizationResult | None = None
        self.sparse_eval_result: OptimizationResult | None = None
        self.sparse_verdict: SparseVerdict | None = None
        # Populated once per run by _populate_objective_program. The
        # ObjectiveProgram's expected_keys drive BO's residual vocabulary
        # directly; expected_targets carries the per-key numeric target the
        # user asked for (template path) or None (LLM path — targets baked
        # into the source formula). No typed-class intermediate.
        self.objective_program: ObjectiveProgram | None = None
        # Populated by _stages_step: the derived multi-stage plan (None
        # when derive_stage_plan can't produce one — e.g. empty objectives
        # — in which case the legacy single-stage
        # _optimization_step runs as a fallback). stage_results carries
        # per-stage outcomes; stage_ids is the flat id list persisted on
        # result.json so /api/run's read-shim can enumerate stage bundles.
        self.stage_plan: StagePlan | None = None
        self.stage_results: list[StageResult] = []
        self.stage_ids: list[str] = []
        # A2b outer-loop state. When the orchestrator emits
        # stage_redesign_requested (judge voted next_action=redesign_topology
        # on some stage), the server-side handler captures the failing
        # lattice + judge reason here so _run_post_confirm's outer while
        # loop can hand them to the planner as a synthetic RetryAttempt
        # and re-run the stages. The counter caps the loop at
        # max_plan_redesigns(config) so an over-eager judge can't spin.
        self.plan_redesign_count: int = 0
        self.pending_redesign_reason: str | None = None
        self.pending_redesign_failing_lattice: LatticeDesign | None = None
        self.pending_redesign_stage_id: str | None = None
        self.budget_event = threading.Event()
        self.budget_value: int | None = None
        self.tuned_lattice: LatticeDesign | None = None
        self.tuned_simulation: SimulationResult | None = None
        self.report_name: str | None = None
        self.retry_history: list[RetryAttempt] = []
        # Backstop against runaway re-planning; verdict LLM controls early exit.
        self.max_retries: int = 24
        self.max_no_improvement_streak: int = 4
        self.best_lattice: LatticeDesign | None = None
        self.best_simulation: SimulationResult | None = None
        self.best_sparse_result: OptimizationResult | None = None
        self.best_sparse_verdict: SparseVerdict | None = None
        self.best_sparse_loss: float | None = None
        self.best_attempt_index: int | None = None
        self._history_finalized: bool = False
        self.chromaticity: Chromaticity | None = None
        self.tuned_chromaticity: Chromaticity | None = None
        self.verification_summary: VerificationSummary | None = None
        # Read fresh per run so tests using monkeypatch.setenv see current
        # values without needing to reload the module.
        self.config: RunConfig = load_run_config_from_env()
        # Populated when the caller supplied files via StartRequest;
        # None means the LLM path runs as before.
        self.lattice_file_path: str | None = None
        self.beam_file_path: str | None = None
        # Optional user-declared VOCS override (fast path only). Empty
        # dict/list mean "no override" — auto-derive as usual.
        self.user_variables: dict[str, VocsVariable] | None = None
        self.user_objectives: list[str] = []

    def push(self, event: str, data: object | None = None) -> None:
        """Safe to call from any thread."""
        payload = {"event": event, "data": data or {}}
        self._loop.call_soon_threadsafe(self._deliver, payload)

    def close(self) -> None:
        """Safe to call from any thread."""
        self._loop.call_soon_threadsafe(self._close)

    def subscribe(self) -> asyncio.Queue[dict | None]:
        """Replay buffered history so late subscribers don't miss early events."""
        q: asyncio.Queue[dict | None] = asyncio.Queue()
        for event in self._history:
            q.put_nowait(event)
        if self._done:
            q.put_nowait(None)
        else:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict | None]) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def _deliver(self, payload: dict) -> None:
        if self._done:
            return
        self._history.append(payload)
        for q in self._subscribers:
            q.put_nowait(payload)

    def _close(self) -> None:
        if self._done:
            return
        self._done = True
        for q in self._subscribers:
            q.put_nowait(None)
        self._subscribers.clear()


class StartRequest(BaseModel):
    prompt: str
    requirements: dict | None = None
    # Server-side path to an Elegant .lte file. When set, the LLM design
    # loop is skipped and the parsed lattice is used directly.
    lattice_file_path: str | None = None
    # Server-side path to a particle-beam distribution file (openPMD HDF5,
    # Elegant SDDS, or Cheetah pickle — dispatched by content sniffing,
    # any extension accepted). When set, the LLM parser is bypassed for
    # beam construction; Twiss + emittance come from the file.
    beam_file_path: str | None = None
    # Optional user-declared VOCS override for the optimization-only fast
    # path. When variables is non-empty it REPLACES auto-derived variables;
    # when objectives is non-empty it REPLACES prompt-derived objectives.
    # Fields that are empty fall back to the same defaults as the LLM path.
    vocs: VocsOverride | None = None


class RunIdRequest(BaseModel):
    run_id: str


class BudgetRequest(BaseModel):
    run_id: str
    budget: int


class DeleteRunsRequest(BaseModel):
    run_ids: list[str]


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _get_run(run_id: str) -> Run:
    runs: dict[str, Run] = app.state.runs
    if run_id not in runs:
        raise HTTPException(status_code=404, detail=f"Unknown run_id {run_id!r}.")
    return runs[run_id]


@app.get("/api/events")
async def api_events(run_id: str):
    run = _get_run(run_id)
    queue = run.subscribe()

    async def stream() -> AsyncIterator[str]:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # Real event (not a comment) so EventSource-side handlers
                    # can observe it — needed to visualize a beating pulse
                    # in the run header on long-running (hpc) sessions and
                    # to detect a stalled socket that hasn't triggered
                    # onerror yet (>45 s gap → client force-reconnects).
                    yield "event: heartbeat\ndata: {}\n\n"
                    continue
                if item is None:
                    return
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
        finally:
            run.unsubscribe(queue)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/upload")
async def api_upload(kind: str, file: UploadFile = File(...)) -> dict[str, str]:
    """Persist an uploaded file for a subsequent /api/start fast-path call.

    Client posts the raw multipart; server writes it under
    ``runs/uploads/<random>/<safe-basename>`` and returns the absolute path
    the client should thread into ``StartRequest.lattice_file_path`` or
    ``.beam_file_path``. Kept separate from ``/api/start`` because the
    upload and the run are naturally independent — a user may upload once
    and start several runs against the same lattice/beam.

    ``kind`` must be ``"lattice"`` or ``"beam"`` and gates the file
    extension: lattice uploads must end in ``.lte``, beam uploads accept
    any extension (the beam reader dispatches by content sniff).
    """
    if kind not in {"lattice", "beam"}:
        raise HTTPException(status_code=400, detail=f"unknown kind {kind!r}")
    raw_name = os.path.basename(file.filename or "").strip() or "upload"
    safe_name = "".join(c for c in raw_name if c.isalnum() or c in "._-") or "upload"
    if kind == "lattice" and not safe_name.lower().endswith(".lte"):
        raise HTTPException(status_code=400, detail="lattice uploads must end in .lte")
    dest_dir = _runs_dir / "uploads" / uuid.uuid4().hex[:12]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / safe_name
    contents = await file.read()
    dest_path.write_bytes(contents)
    return {"path": str(dest_path.resolve()), "size": str(len(contents))}


@app.post("/api/start")
async def api_start(req: StartRequest):
    loop = asyncio.get_running_loop()
    run_id = uuid.uuid4().hex[:12]
    run = Run(run_id=run_id, loop=loop, prompt=req.prompt)

    prefilled: ParsedRequirements | None = None
    if req.requirements is not None:
        try:
            prefilled = ParsedRequirements.model_validate(req.requirements)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400, detail=_format_validation_error(exc)
            ) from exc

    if req.lattice_file_path is not None or req.beam_file_path is not None:
        errors = _validate_ingest_paths(req.lattice_file_path, req.beam_file_path)
        if errors:
            raise HTTPException(status_code=400, detail="; ".join(errors))
        run.lattice_file_path = req.lattice_file_path
        run.beam_file_path = req.beam_file_path

    if req.vocs is not None:
        # Empty dict/list means "no override" — leave the Run defaults so the
        # auto-derivation runs as if vocs hadn't been supplied at all.
        if req.vocs.variables:
            run.user_variables = dict(req.vocs.variables)
        if req.vocs.objectives:
            run.user_objectives = list(req.vocs.objectives)

    app.state.runs[run_id] = run
    thread = threading.Thread(
        target=_run_pipeline,
        args=(run, prefilled),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id}


def _validate_ingest_paths(
    lattice_file_path: str | None, beam_file_path: str | None
) -> list[str]:
    """Cheap up-front validation for user-supplied file paths.

    Rejects paths that don't exist, aren't files, or (for lattice files)
    aren't `.lte`. Beam files accept arbitrary extensions — the beam
    reader dispatches by content sniffing — but we still confirm the
    path resolves to an actual readable file before starting a run.
    """
    errors: list[str] = []
    if lattice_file_path is not None:
        p = Path(lattice_file_path)
        if not p.exists():
            errors.append(f"lattice_file_path {lattice_file_path!r} does not exist")
        elif not p.is_file():
            errors.append(f"lattice_file_path {lattice_file_path!r} is not a file")
        elif p.suffix.lower() != ".lte":
            errors.append(
                f"lattice_file_path {lattice_file_path!r} must end in .lte "
                f"(got {p.suffix!r})"
            )
    if beam_file_path is not None:
        p = Path(beam_file_path)
        if not p.exists():
            errors.append(f"beam_file_path {beam_file_path!r} does not exist")
        elif not p.is_file():
            errors.append(f"beam_file_path {beam_file_path!r} is not a file")
    return errors


@app.post("/api/stop")
async def api_stop(req: RunIdRequest):
    run = _get_run(req.run_id)
    run.stop_event.set()
    run.budget_event.set()
    run.push("restart", {"prompt": run.prompt})
    run.close()
    return {"ok": True}


@app.post("/api/set_budget")
async def api_set_budget(req: BudgetRequest):
    run = _get_run(req.run_id)
    cap = max_budget(run.config)
    if not (1 <= req.budget <= cap):
        raise HTTPException(
            status_code=400,
            detail=(f"Budget must be between 1 and {cap} in {run.config.mode!r} mode."),
        )
    run.budget_value = req.budget
    run.budget_event.set()
    return {"ok": True}


class SetModeRequest(BaseModel):
    mode: str


@app.get("/api/mode")
async def api_get_mode():
    """Return the effective mode + the modes the UI switcher can offer."""
    return {
        "mode": get_current_mode(),
        "default": DEFAULT_RUN_MODE,
        "available": sorted(_VALID_MODES),
    }


@app.post("/api/mode")
async def api_set_mode(req: SetModeRequest):
    """Switch the process-wide mode override. Rejects the switch while a
    run is active — mid-flight mode changes would confuse the pipeline
    (budget caps, retry caps, and autonomy branch all key off the mode
    that was frozen at run start via _emit_run_meta)."""
    active = [rid for rid, r in app.state.runs.items() if not r.stop_event.is_set()]
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot switch mode while {len(active)} run(s) are active. "
                f"Stop the run first."
            ),
        )
    try:
        canon = set_current_mode(req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"mode": canon}


@app.get("/api/runs")
async def api_runs():
    if not _runs_dir.exists():
        return []
    summaries = []
    for run_dir in _runs_dir.iterdir():
        if not run_dir.is_dir():
            continue
        result_path = run_dir / "result.json"
        if not result_path.exists():
            continue
        data = json.loads(result_path.read_text())
        summaries.append(
            {
                "id": run_dir.name,
                "name": data.get("name", run_dir.name),
                "status": data.get("status", "unknown"),
                "best_loss": data.get("best_loss"),
                "date": data.get("date"),
                "prompt": data.get("prompt", ""),
            }
        )
    summaries.sort(key=lambda r: r.get("date") or "", reverse=True)
    return summaries


@app.post("/api/runs/delete")
async def api_runs_delete(req: DeleteRunsRequest):
    runs_root = _runs_dir.resolve()
    deleted: list[str] = []
    failed: list[dict[str, str]] = []
    for run_id in req.run_ids:
        if not _RUN_ID_RE.match(run_id):
            failed.append({"id": run_id, "error": "invalid id"})
            continue
        run_dir = (_runs_dir / run_id).resolve()
        try:
            run_dir.relative_to(runs_root)
        except ValueError:
            failed.append({"id": run_id, "error": "outside runs dir"})
            continue
        if not run_dir.is_dir():
            failed.append({"id": run_id, "error": "not found"})
            continue
        try:
            shutil.rmtree(run_dir)
        except OSError as exc:
            failed.append({"id": run_id, "error": str(exc)})
            continue
        deleted.append(run_id)
        app.state.runs.pop(run_id, None)
    return {"deleted": deleted, "failed": failed}


@app.get("/api/run/{run_id}")
async def api_run(run_id: str):
    run_dir = _runs_dir / run_id
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Run not found.")
    result = json.loads(result_path.read_text())
    artifacts: dict[str, object] = {}
    for key, filename in result.get("artifacts", {}).items():
        path = run_dir / filename
        if not path.exists():
            continue
        if filename.endswith(".json"):
            artifacts[key] = json.loads(path.read_text())
        else:
            artifacts[key] = path.read_text()
    result["artifacts"] = artifacts
    # Dual-emit: return per-stage artifact bundles alongside the flat
    # ``artifacts`` map. Legacy runs (no ``stage_ids`` key) get a synthetic
    # ``"legacy"`` stage so the frontend has one code path. Commit 5 does
    # the JS reshaping; today's frontend ignores the new key silently.
    result["stages"] = _load_stage_bundles(run_dir, result)
    # Surface the persisted run_meta so past-run rehydrate can render the
    # same mode/backend pills the live SSE handler renders. Older runs
    # written before C6 won't have it — returning None keeps the client
    # code path uniform (`if data.run_meta`) rather than 404-branching.
    run_meta_path = run_dir / "run_meta.json"
    if run_meta_path.exists():
        try:
            result["run_meta"] = json.loads(run_meta_path.read_text())
        except json.JSONDecodeError:
            result["run_meta"] = None
    else:
        result["run_meta"] = None
    return result


def _load_stage_bundles(run_dir, result_json: dict) -> list[dict]:
    stage_ids = result_json.get("stage_ids") or []
    if not stage_ids:
        # Legacy shape: synthesize one bundle whose artifacts point at the
        # top-level flat files so the reader has a uniform structure.
        return [
            {
                "id": "legacy",
                "artifacts": dict(result_json.get("artifacts", {})),
            }
        ]
    bundles: list[dict] = []
    for sid in stage_ids:
        stage_dir = run_dir / "stages" / sid
        if not stage_dir.exists() or not stage_dir.is_dir():
            continue
        bundle_artifacts: dict[str, object] = {}
        for entry in sorted(stage_dir.iterdir()):
            if not entry.is_file():
                continue
            key = entry.stem
            if entry.suffix == ".json":
                bundle_artifacts[key] = json.loads(entry.read_text())
            else:
                bundle_artifacts[key] = entry.read_text()
        bundles.append({"id": sid, "artifacts": bundle_artifacts})
    return bundles


def _emit_run_meta(run: Run) -> None:
    """Push a run_meta event with the mode + backend info the UI needs to
    render a mode-aware layout (autonomous vs gated), then persist the
    same payload as run_meta.json so past-run rehydrate can render the
    matching pills without inventing a synthesis path. Fired once per
    run, right at the top of _run_pipeline so every SSE consumer knows
    the mode before any other event lands.
    """
    plan = plan_verification(run.config)
    payload = {
        "run_id": run.run_id,
        "mode": run.config.mode,
        "autonomous": _mode_is_autonomous(run.config),
        "primary_backend": plan.primary_backend,
        "verifier_backend": plan.verifier_backend,
        "max_budget": max_budget(run.config),
        "max_stage_retries": max_stage_retries(run.config),
        "seed": run.seed,
        "fast_path": {
            "lattice": run.lattice_file_path is not None,
            "beam": run.beam_file_path is not None,
        },
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    run.push("run_meta", payload)
    _save_artifact(run, "run_meta.json", payload)


def _run_post_confirm(run: Run) -> None:
    """Run the pipeline chain that starts once ``confirmed_requirements``
    is set: design → budget → stages → report. Shared between the
    explicit-prefill path (user or fast-path supplied requirements) and
    the hpc-mode auto-confirm path (LLM parsed, mode is autonomous so we
    don't wait for a human Confirm click).

    A2b outer redesign loop: after ``_stages_step`` finishes, if the
    orchestrator captured a ``stage_redesign_requested`` vote on
    ``run.pending_redesign_reason`` AND we're still under the run mode's
    ``max_plan_redesigns`` cap, re-invoke the planner with the failing
    lattice as a synthetic ``RetryAttempt`` and re-run the stages. This
    lets the judge escape a wrong-topology situation without the run
    ending in a suboptimal lattice.
    """
    if not _guard_incoming_beam(run):
        return
    _populate_objective_program(run)
    if _design_loop(run):
        _apply_user_objectives(run)
        if _budget_step(run):
            _stages_step(run)
            # Outer redesign loop. Each iteration consumes a pending
            # redesign vote (if any), asks the planner for a fresh
            # topology, resets the mid-pipeline state, and re-runs
            # stages. The cap-check lives inside _consume_pending_redesign
            # so a single well-placed exit condition governs the loop.
            while _consume_pending_redesign(run):
                _stages_step(run)
    _report_step(run)


def _snapshot_failing_stage(run: Run, stage_id: str | None) -> dict[str, object]:
    """Extract a physics snapshot from the stage that voted
    ``redesign_topology`` so the planner's retry prompt shows the LLM
    what the OPTIMIZER actually produced, not just the judge's
    compressed critique.

    Observables-agnostic by design — nothing hardcodes Twiss or a
    particular backend. Whatever the ObjectiveProgram's residual dict
    returned is what surfaces as ``residuals``; whatever the
    SimulationOutput populated (Twiss exit for every backend, plus
    twiss_scalars / matrix_R_cumulative / normalized-emittance fields
    when the backend exposes them) surfaces as ``observables``. That
    way a run whose LLM wrote a custom momentum-resolution objective
    sees R_16 in the snapshot alongside the residual; a ring-tuning
    run sees ν, ξ, α_c; a Twiss-match run sees β and α. The planner's
    retry-prompt renderer walks whatever's populated without knowing
    the field list up front.

    Reads ``run.stage_results`` (populated by ``run_stage_plan`` before
    ``_stages_step`` returns) for the winning attempt of ``stage_id``,
    plus ``run.objective_program`` for the LLM-authored rationale
    that BO minimized against. Returns a dict with keys that map 1:1
    onto :class:`RetryAttempt`'s A2c optional fields; missing keys
    (unknown stage_id, no optimization_result, etc.) simply don't get
    populated on the RetryAttempt and the retry-prompt renderer omits
    them.
    """
    snapshot: dict[str, object] = {}
    if stage_id is None:
        return snapshot
    stage_result = next(
        (r for r in run.stage_results if r.stage_id == stage_id), None
    )
    if stage_result is None:
        return snapshot
    opt = stage_result.optimization_result
    if opt is not None:
        snapshot["best_loss"] = opt.best_loss
        snapshot["initial_loss"] = opt.initial_loss
        snapshot["loss_trace_sample"] = _sample_loss_trace(opt.iterations)
        # Residuals: the exact dict BO minimized at its best point. This
        # IS the ObjectiveProgram's return value — whatever residual
        # keys the LLM chose (canonical or custom), the planner sees
        # them here.
        if opt.best_losses is not None:
            snapshot["residuals"] = _sanitize_residuals(opt.best_losses)
    sim = stage_result.simulation_result
    if sim is not None and sim.status == "ok":
        observables = _collect_lattice_observables(sim, run)
        if observables:
            snapshot["observables"] = observables
    if run.objective_program is not None and run.objective_program.rationale:
        snapshot["objective_program_rationale"] = (
            run.objective_program.rationale[:400]
        )
    return snapshot


def _sanitize_residuals(losses: dict[str, float]) -> dict[str, float]:
    """Keep only finite float residuals from ``losses``. NaN / inf
    would render as ``nan`` / ``inf`` in the prompt which the LLM
    might misread as a well-defined target — better to drop those
    keys entirely and let the planner see 'this residual wasn't
    reported'."""
    clean: dict[str, float] = {}
    for k, v in losses.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            clean[k] = fv
    return clean


def _collect_lattice_observables(
    sim: SimulationResult, run: Run
) -> dict[str, float]:
    """Adaptive walk of everything the tuned lattice's simulation
    populated that's worth showing the planner LLM. Never fails —
    missing fields simply don't appear in the returned dict.

    Sources:
      * ``SimulationResult.outgoing`` (always available) — exit Twiss
        (β, α, σ, η, energy).
      * ``run.tuned_chromaticity`` — ξ_x, ξ_y (populated when the run
        included chromaticity objectives; the reporter uses the same
        surface).
      * Twiss scalars from ring runs (α_c, ν_x, ν_y, U_0, damping
        times) — not directly reachable from the flat SimulationResult;
        deferred until the pipeline caches the SimulationOutput
        subclass on Run (documented in module docstring).
    """
    obs: dict[str, float] = {}
    out = sim.outgoing
    for field, label in (
        ("beta_x_m", "beta_x [m]"),
        ("alpha_x", "alpha_x"),
        ("beta_y_m", "beta_y [m]"),
        ("alpha_y", "alpha_y"),
        ("sigma_x_m", "sigma_x [m]"),
        ("sigma_y_m", "sigma_y [m]"),
        ("dispersion_x_m", "dispersion_x [m]"),
        ("dispersion_y_m", "dispersion_y [m]"),
    ):
        val = getattr(out, field, None)
        if val is None:
            continue
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        # Drop rows that read as pure noise (zero dispersion on a
        # dispersion-free lattice would clutter the prompt without
        # signal). Twiss β / α always show — they're never
        # meaningfully "trivially zero".
        if field.startswith("dispersion_") and abs(fv) < 1.0e-12:
            continue
        if field.startswith("sigma_") and abs(fv) < 1.0e-15:
            continue
        obs[label] = fv
    # Ring-adjacent scalars the pipeline caches separately from the
    # SimulationResult when a run's problem includes chromaticity.
    chrom = run.tuned_chromaticity or run.chromaticity
    if chrom is not None and chrom.well_defined:
        if chrom.xi_x is not None:
            obs["chromaticity_x"] = float(chrom.xi_x)
        if chrom.xi_y is not None:
            obs["chromaticity_y"] = float(chrom.xi_y)
    return obs


def _sample_loss_trace(iterations: list) -> list[float] | None:
    """Downsample the loss trace to at most 6 finite floats — first,
    best, last, plus up to 3 interior samples evenly spaced. Returns
    ``None`` when there's nothing worth showing (empty trace, all-None
    losses)."""
    if not iterations:
        return None
    losses = [
        float(it.loss)
        for it in iterations
        if it.loss is not None
        and isinstance(it.loss, (int, float))
        and math.isfinite(float(it.loss))
    ]
    if not losses:
        return None
    if len(losses) <= 6:
        return losses
    # First, three evenly-spaced interior, last. Then add the best
    # separately if it isn't already one of those.
    n = len(losses)
    picks = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    sampled = [losses[i] for i in sorted(set(picks))]
    best_i = min(range(n), key=lambda i: losses[i])
    if losses[best_i] not in sampled:
        sampled.append(losses[best_i])
        sampled.sort()
    return sampled


def _consume_pending_redesign(run: Run) -> bool:
    """When the last ``_stages_step`` pass captured a redesign vote,
    invoke the planner with a synthetic RetryAttempt built from the
    failing lattice + judge's reason, reset the stage-scoped state, and
    return True so the caller re-invokes ``_stages_step``. Returns
    False when there's no pending vote or the cap has been reached.

    Cap behavior: ``max_plan_redesigns(run.config)`` is the ceiling on
    how many redesigns a single run can trigger. Test mode is 0
    (deterministic single-lattice runs); dev/hpc allow up to 2.
    Hitting the cap clears the pending fields (so a subsequent stages
    pass would see them as absent) and logs at INFO — the run still
    completes with the last stages result rather than aborting.

    Redesign flow when triggered:
      1. Build ``RetryAttempt`` — the planner treats it the same as a
         validation-error retry, but ``verdict_reason`` carries the
         stage judge's physics-informed critique so the LLM knows WHY
         the topology was wrong.
      2. Re-invoke ``design_lattice_with_constraint_retry`` with the
         appended attempt in ``run.retry_history``; on planner failure
         we log at WARNING and return False (accepting the current
         lattice — same shape as any planner failure during the
         initial ``_design_loop``).
      3. Reset the stage-scoped state so ``_stages_step`` reruns
         cleanly: ``simulation_result``, ``optimization_problem``,
         ``stage_plan / stage_results / stage_ids``, ``tuned_lattice /
         tuned_simulation``, ``objective_program``, ``chromaticity``.
         ``confirmed_requirements`` and ``typed_objectives`` stay
         (topology changed, but the goal and its typed decomposition
         didn't) so ``_populate_objective_program`` doesn't need to
         re-fire.
      4. Re-simulate + re-derive the whole-run problem on the new
         lattice so the next ``_stages_step`` has a fresh coverage
         sample and a fresh derived VOCS.
    """
    if run.pending_redesign_reason is None:
        return False
    cap = max_plan_redesigns(run.config)
    if run.plan_redesign_count >= cap:
        logger.info(
            "plan-redesign cap (%d) reached on run %s; accepting last stages "
            "result instead of triggering another redesign (reason was: %s)",
            cap,
            run.run_id,
            run.pending_redesign_reason[:200],
        )
        # Clear pending so a re-invoked _stages_step doesn't see a stale
        # vote. Note that plan_redesign_count is NOT reset — the run's
        # remaining budget for redesigns is exhausted.
        run.pending_redesign_reason = None
        run.pending_redesign_failing_lattice = None
        run.pending_redesign_stage_id = None
        return False

    reason = run.pending_redesign_reason
    failing = run.pending_redesign_failing_lattice or run.lattice_design
    stage_id = run.pending_redesign_stage_id
    if failing is None or run.confirmed_requirements is None:
        # Defensive: no lattice to hand the planner. Clear pending and
        # bail — same "just report what we have" shape as cap-hit.
        run.pending_redesign_reason = None
        run.pending_redesign_failing_lattice = None
        run.pending_redesign_stage_id = None
        return False

    attempt_index = len(run.retry_history) + 1
    physics = _snapshot_failing_stage(run, stage_id)
    run.retry_history.append(
        RetryAttempt(
            attempt_index=attempt_index,
            lattice=failing,
            sim_status="ok",  # the failing lattice DID simulate — the judge just wants a different topology
            verdict_reason=(
                f"Stage {stage_id!r} judge voted redesign_topology: {reason}"
            )[:800],
            verdict_confidence="high",
            was_feasible=False,
            sparse_best_loss=None,
            best_loss=physics.get("best_loss"),
            initial_loss=physics.get("initial_loss"),
            loss_trace_sample=physics.get("loss_trace_sample"),
            residuals=physics.get("residuals"),
            observables=physics.get("observables"),
            objective_program_rationale=physics.get("objective_program_rationale"),
        )
    )
    run.push(
        "plan_redesigning",
        {
            "redesign_index": run.plan_redesign_count + 1,
            "max_redesigns": cap,
            "reason": reason,
            "stage_id": stage_id,
        },
    )
    # Clear pending BEFORE re-planning so a planner exception falls
    # through to the same "no redesign happened" shape as an empty vote.
    run.pending_redesign_reason = None
    run.pending_redesign_failing_lattice = None
    run.pending_redesign_stage_id = None

    try:
        new_design = _replan_after_redesign_request(run)
    except Exception as exc:
        logger.warning(
            "plan-redesign re-invocation of planner failed on run %s (%s); "
            "keeping current lattice",
            run.run_id,
            exc,
        )
        return False

    # Reset stage-scoped state. Preserved: confirmed_requirements,
    # typed_objectives, objective_program (LLM-authored, derived from
    # requirements not lattice), retry_history (accumulates across
    # redesigns), user_variables (an explicit override the caller
    # asserted).
    run.lattice_design = new_design
    run.simulation_result = None
    run.optimization_problem = None
    run.stage_plan = None
    run.stage_results = []
    run.stage_ids = []
    run.tuned_lattice = None
    run.tuned_simulation = None
    run.chromaticity = None
    run.tuned_chromaticity = None
    run.optimization_result = None
    run.plan_redesign_count += 1

    # Persist + emit the fresh lattice under the standard step-planner
    # "done" frame so the frontend rerenders sec-planner with the new
    # design (physicists reviewing the run will see BOTH lattices — the
    # planner section always shows the most-recent one; the earlier
    # attempts live in run.retry_history and are surfaced by the
    # per-attempt panel).
    _save_artifact(run, "lattice.json", new_design.model_dump(mode="json"))
    run.push("lattice_design", new_design.model_dump(mode="json"))
    _simulation_step(run)
    # _stages_step re-derives OptimizationProblem from lattice_design +
    # user_variables, so we don't need to preserve the old one.
    return True


def _replan_after_redesign_request(run: Run) -> LatticeDesign:
    """Invoke the LLM planner with ``run.retry_history`` (already
    augmented with a synthetic RetryAttempt describing the redesign
    request) and return the fresh LatticeDesign. Isolated in its own
    helper so unit tests can stub it and drive _consume_pending_redesign
    end-to-end without hitting a real LLM. Applies the same
    augment-units pass ``_design_step`` does so downstream code
    (physics-derivations, VOCS bounds) sees a consistent lattice.
    """
    assert run.confirmed_requirements is not None
    config = resolve_report_llm_config()
    design, _violations = design_lattice_with_constraint_retry(
        run.confirmed_requirements,
        config,
        prior_attempts=list(run.retry_history),
    )
    return augment_lattice_units(
        beam_for_pipeline(run.confirmed_requirements), design
    )


def _run_pipeline(run: Run, prefilled: ParsedRequirements | None) -> None:
    error: str | None = None
    try:
        _emit_run_meta(run)
        _save_artifact(run, "prompt.txt", run.prompt)
        if prefilled is None:
            # Post-D unified parser: always run _parse_step, with beam
            # and lattice file contexts loaded up front so the LLM
            # sees the physics of whatever the user uploaded alongside
            # any typed prompt. When the LLM path is unavailable (env
            # unset / monkey-patched / API error), _parse_step falls
            # back to a deterministic ParsedRequirements built from the
            # beam file — preserving CI/tests as a specific corner
            # rather than as the default.
            beam: BeamInput | None = None
            beam_summary: str | None = None
            if run.beam_file_path is not None:
                beam_context = _load_beam_file_context(run)
                if beam_context is None:
                    # Beam-file loading failed and the error was already
                    # pushed by the loader. Bail cleanly — the finally
                    # block will finalize the run.
                    return
                beam, beam_summary = beam_context
            lattice: LatticeDesign | None = None
            lattice_summary: str | None = None
            if run.lattice_file_path is not None:
                lattice_context = _load_lattice_file_context(run)
                if lattice_context is not None:
                    lattice, lattice_summary = lattice_context
                # A lattice_file parse failure here is silent — the
                # authoritative parse happens later in
                # _design_from_lattice_file where the error is
                # load-bearing. This just skips the LLM context slot.
            _parse_step(
                run,
                beam=beam,
                beam_summary=beam_summary,
                lattice=lattice,
                lattice_summary=lattice_summary,
            )
            # Auto-adopt the parse ONLY in autonomous (hpc) mode where
            # there's no human at the terminal to click Confirm. dev / test
            # / any interactive mode stops here and waits for a second
            # /api/start call carrying the user's confirmed (possibly
            # edited) requirements — even when the user uploaded files.
            # File uploads are inputs, not a signal to bypass review; the
            # user still gets to see the parsed goal + objectives + typed
            # objectives before BO burns through the evaluation budget.
            if (
                _mode_is_autonomous(run.config)
                and run.parsed_requirements is not None
            ):
                run.confirmed_requirements = run.parsed_requirements
                _run_post_confirm(run)
        else:
            run.parsed_requirements = prefilled
            run.confirmed_requirements = prefilled
            _save_artifact(run, "requirements.json", prefilled.model_dump(mode="json"))
            # Explicit prefill (test fixtures, periodic-solution E2E) —
            # the LLM parser didn't run because the caller handed us a
            # fully-formed ParsedRequirements. Emit `skipped` so the
            # frontend can distinguish "we ran and succeeded" from "we
            # deliberately bypassed the LLM."
            run.push(
                "step",
                {
                    "step": "step-parser",
                    "status": "skipped",
                    "reason": "requirements pre-supplied",
                },
            )
            run.push("section", {"id": "sec-requirements"})
            run.push("requirements", prefilled.model_dump(mode="json"))
            _run_post_confirm(run)
        run.push("done", {"run_id": run.run_id})
    except Exception as exc:
        error = str(exc)
        run.push("error_msg", {"message": error})
    finally:
        _finalize_run(run, error)
        run.close()


def _apply_user_objectives(run: Run) -> None:
    """Overwrite parsed objectives with the user's VOCS declaration.

    Called after _design_loop succeeds so it also overrides whatever the
    lattice-file bypass carried through from the prompt. Re-runs the
    loose→typed transform so downstream evaluators see the user-declared
    objectives, not the ones from the original prompt.
    """
    if not run.user_objectives or run.confirmed_requirements is None:
        return
    run.confirmed_requirements = run.confirmed_requirements.model_copy(
        update={"objectives": list(run.user_objectives)}
    )
    # Persisted so a past-run replay shows the effective objectives, not
    # the prompt-derived ones that were superseded.
    _save_artifact(
        run,
        "requirements.json",
        run.confirmed_requirements.model_dump(mode="json"),
    )
    run.push("requirements", run.confirmed_requirements.model_dump(mode="json"))
    _populate_objective_program(run)


_CHROM_KEYS = {"chrom_x_match", "chrom_y_match"}


def _build_coverage_sample(
    run: Run, problem: OptimizationProblem
) -> SimulationOutput | None:
    """Build a dry-run ``SimulationOutput`` rich enough that a well-written
    LLM objective program doesn't AttributeError / IndexError / return None
    on its coverage check.

    Returns ``None`` when ``run.simulation_result`` isn't populated yet
    (nothing to build a sample from). Otherwise fabricates a
    :class:`SimulationOutput` whose surface matches what the actual
    per-iteration evaluator hands the program:
      * ``.result`` — the initial simulation the pipeline already computed
        (real numbers, so a program that reads ``result.outgoing.beta_x_m``
        gets a plausible finite value).
      * ``.chromaticity`` — a stub with ``well_defined=True`` attached
        WHEN the problem's objective set includes ``chrom_x_match`` /
        ``chrom_y_match``, so the canonical guard ``if chrom is None
        or not chrom.well_defined: return None`` doesn't trip on the
        dry run and silently discard an otherwise-valid ξ-reading
        program.

    Deliberately does NOT populate ``per_element_full`` — the base
    :class:`SimulationOutput` doesn't carry it, and a program that
    reads a backend-native subclass field ('sim_output.per_element_full[-1]')
    on a bare sample would still IndexError. That's a broader failure
    mode a follow-up commit will address by caching the actual
    ``SimulationOutput`` subclass from the initial simulate call
    (today only the flat ``SimulationResult`` is persisted on ``Run``);
    for now the chromaticity fix unblocks the ξ objectives that were
    the most-common silent-discard case.
    """
    if run.simulation_result is None:
        return None
    sample = SimulationOutput(result=run.simulation_result)
    if _CHROM_KEYS & set(problem.objectives.keys()):
        from .chromaticity import Chromaticity

        sample.chromaticity = Chromaticity(
            xi_x=0.0, xi_y=0.0, well_defined=True
        )
    else:
        # Explicit None so the attribute EXISTS on the wrapper — a program
        # that does `chrom = getattr(sim_output, 'chromaticity', None)`
        # gets None back (as expected on a non-ξ problem) instead of
        # AttributeError inside the coverage check itself.
        sample.chromaticity = None
    return sample


def _program_kwarg_for(run: Run, problem: OptimizationProblem) -> ObjectiveProgram:
    """Return a program guaranteed to cover ``problem.objectives``.

    Preferred: ``run.objective_program`` (populated once per run by
    :func:`_populate_objective_program`). When it fails the coverage
    dry-run (LLM emitted a key the problem doesn't have, or vice versa),
    fall back to the deterministic template composition built directly
    from ``confirmed_requirements`` — its keys match by construction for
    every template-recognized objective the user typed.

    Uses :func:`_build_coverage_sample` to build a rich dry-run sample
    (stub ``chromaticity`` attached when the problem has ξ objectives)
    so a program that reads ``sim_output.chromaticity`` isn't silently
    discarded.
    """
    assert run.confirmed_requirements is not None
    program = run.objective_program
    sample = _build_coverage_sample(run, problem)
    expected_keys = set(problem.objectives.keys())

    def _covers(p: ObjectiveProgram) -> bool:
        return sample is None or program_covers_problem(p, expected_keys, sample)

    if program is not None and _covers(program):
        return program

    # Deterministic-only fallback: templates from the free-text objectives.
    # Never raises for objectives the current program handled — the current
    # program's existence implies the input was renderable at least once.
    try:
        fallback = render_objective_program(
            list(run.confirmed_requirements.objectives),
            goal=run.confirmed_requirements.goal,
            config=None,
        )
    except ObjectivesUnprocessable:
        # Prose input; templates can't render. Return the (imperfect)
        # program we have — its residual mismatch surfaces per-iteration.
        assert program is not None, (
            "no objective program and templates can't render — "
            "_populate_objective_program should have refused the run earlier"
        )
        return program
    return fallback


def _populate_objective_program(run: Run) -> None:
    """Turn the user's confirmed free-text objectives into an
    :class:`ObjectiveProgram` for downstream Xopt evaluators.

    Calls :func:`render_objective_program`, which handles the full routing
    matrix: empty → final-β fallback, all-templated → deterministic template
    composition, mixed / prose / constraint → LLM. When the LLM path is
    required but unavailable, ``render_objective_program`` raises
    :class:`ObjectivesUnprocessable` — this function catches it once to
    push a rich, user-visible ``step-error`` event with the specific
    untemplated strings surfaced, then re-raises so the outer
    ``_run_pipeline`` try/except finalizes the run without launching BO.
    Refusing to run is the load-bearing fix from the adversarial verify
    pass: silent β-minimization when the pipeline can't parse the user's
    intent has burned the user twice and must not repeat.

    Downstream consumers (orchestrator, reporter, quality gate) all read
    the ``ObjectiveProgram`` directly — the pre-refactor typed_objectives
    round-trip is gone, so this function's only outputs are
    ``run.objective_program`` and the step event.
    """
    assert run.confirmed_requirements is not None
    try:
        config = resolve_report_llm_config()
    except Exception:
        # No LLM config resolvable (env vars unset or the resolver was
        # monkey-patched to fail in tests). Pass None so
        # render_objective_program takes only the deterministic branches;
        # if the input needs the LLM (constraint, prose, mixed) it will
        # raise ObjectivesUnprocessable and we surface a user-visible refusal.
        config = None
    try:
        run.objective_program = render_objective_program(
            list(run.confirmed_requirements.objectives),
            goal=run.confirmed_requirements.goal,
            config=config,
        )
    except ObjectivesUnprocessable as exc:
        run.push(
            "step",
            {
                "step": "step-objectives",
                "status": "error",
                "message": str(exc),
                "untemplated": exc.untemplated,
                # UI hint: this is the load-bearing signal the frontend
                # can use to render a red banner ("we cannot score this
                # prompt without an LLM; either configure one or rewrite
                # your objective in β/α/ξ terms") — much better than a
                # silent β-minimization run.
                "refused": True,
            },
        )
        raise
    _save_artifact(
        run,
        "objective_program.json",
        {
            "name": run.objective_program.name,
            "source": run.objective_program.source,
            "rationale": run.objective_program.rationale,
            "expected_keys": run.objective_program.expected_keys,
            "expected_targets": run.objective_program.expected_targets,
        },
    )
    # deterministic=True means "no LLM was involved in generating this
    # program" — a template-composed or fallback program. LLM programs get
    # the flag false so the frontend can badge them accordingly.
    deterministic = run.objective_program.name != "llm_generated"
    run.push(
        "step",
        {
            "step": "step-objectives",
            "status": "done",
            "deterministic": deterministic,
            "program_name": run.objective_program.name,
            "program_rationale": run.objective_program.rationale,
        },
    )




def _guard_incoming_beam(run: Run) -> bool:
    """Reject the run early when it needs a beam the executor can't resolve.

    Post-B2 periodic runs are supported (routed to Elegant's matched=1
    solver via :func:`_backend_kwargs_for_run`); the only remaining
    rejection case is an unresolved ``BeamFileReference`` reaching this
    point without ingestion having converted it — a pipeline bug, but
    surfacing it here beats crashing inside :func:`resolved_beam`.
    Returns True when the run is OK to proceed, False when rejected.
    """
    assert run.confirmed_requirements is not None
    incoming = run.confirmed_requirements.incoming
    if isinstance(incoming, BeamFileReference):
        run.push("step", {"step": "step-parser", "status": "error"})
        run.push(
            "error_msg",
            {
                "message": (
                    f"beam file reference {incoming.path!r} reached the "
                    "pipeline unresolved — the ingestion layer must convert "
                    "BeamFileReference to a described beam before dispatch."
                )
            },
        )
        return False
    return True


def _backend_kwargs_for_run(run: Run) -> dict[str, object]:
    """Backend + matched + executor kwargs for simulate_design /
    run_optimization / run_stage_plan on this run.

    Periodic runs route to Elegant with matched=1 (Cheetah has no
    periodic solver — see plan/BackendChoice.md); every other run keeps
    the pre-B2 default of Cheetah + transport.

    ``executor`` (F1a) is the :class:`~agentic_accelerator_design.execution.ExecutionBackend`
    selected by :class:`RunConfig.execution_backend` — "local"
    (in-process, default) today, "globus" / "slurm" later. Resolved via
    :func:`get_execution_backend` so an invalid config value would surface
    here rather than mid-BO-iteration."""
    assert run.confirmed_requirements is not None
    from .execution import get_execution_backend

    executor = get_execution_backend(run.config.execution_backend)
    if is_periodic_run(run.confirmed_requirements):
        return {"backend": "elegant", "matched": True, "executor": executor}
    return {"backend": "cheetah", "matched": False, "executor": executor}


def _load_beam_file_context(run: Run) -> tuple[BeamInput, str] | None:
    """Load beam from run.beam_file_path and build a summary for the parser.

    Returns ``(beam, summary)`` on success, or ``None`` on failure (after
    pushing an error event so ``_run_pipeline`` can bail cleanly). The
    beam-file path is authoritative for the ``incoming`` field regardless
    of what the LLM parser emits — file wins on beam data.
    """
    assert run.beam_file_path is not None
    try:
        beam_obj = read_beam_file(run.beam_file_path)
        beam = cheetah_beam_to_beam_input(beam_obj)
    except (BeamFormatError, BeamStatisticsError) as exc:
        run.push("step", {"step": "step-parser", "status": "error"})
        run.push(
            "error_msg",
            {"message": f"failed to ingest beam file {run.beam_file_path!r}: {exc}"},
        )
        return None
    return beam, build_beam_summary(beam)


def _load_lattice_file_context(run: Run) -> tuple[LatticeDesign, str] | None:
    """Parse run.lattice_file_path and build a summary for the parser.

    Returns ``(lattice, summary)`` on success, or ``None`` on parse failure
    (silent — the lattice will be re-parsed and error-reported by
    ``_design_from_lattice_file`` downstream where the failure is
    load-bearing). The summary is context for the parser LLM only; a
    missing lattice_summary just means the LLM synthesizes a goal without
    topology context.
    """
    assert run.lattice_file_path is not None
    try:
        text = Path(run.lattice_file_path).read_text()
        parsed = parse_lte(text)
    except (OSError, LteParseError):
        return None
    return parsed.lattice, build_lattice_summary(parsed.lattice)


def _deterministic_requirements_from_context(
    run: Run,
    beam: BeamInput | None,
    lattice: LatticeDesign | None,
) -> ParsedRequirements:
    """Build ParsedRequirements without calling the LLM parser.

    Used only when the LLM path is unavailable (config resolution error,
    LLM call error, JSON parse error, ParsedRequirements validation
    error) — preserves the pre-unified-parser fast-path behavior as an
    LLM-outage backstop. When a beam was loaded from file, its data
    populates ``incoming``; when a lattice was loaded from file, its name
    is mentioned in the goal string; the user's typed prompt (if any)
    lands in ``objectives`` verbatim as it did on the pre-D fast path.
    """
    if beam is not None:
        assert run.beam_file_path is not None
        beam_name = Path(run.beam_file_path).name
        goal_parts = [
            f"Optimize the user-supplied lattice against the ingested "
            f"beam distribution `{beam_name}`."
        ]
        if lattice is not None:
            goal_parts.append(
                f"Lattice `{lattice.name}` has {len(lattice.elements)} "
                "elements."
            )
        return ParsedRequirements(
            goal=" ".join(goal_parts),
            incoming=BeamDescription(beam=beam),
            objectives=[run.prompt] if run.prompt else [],
            notes=NotesBundle(beam=f"Beam file: {run.beam_file_path}"),
        )
    # No beam file → deterministic fallback can't synthesize a plausible
    # `incoming`. Bubble up so the caller can decide (today: this path
    # only fires when we tried the LLM and it failed AND there's no beam
    # file, which is a genuine error state — surface it clearly rather
    # than fabricate a beam).
    raise RuntimeError(
        "deterministic fallback requires a beam file to construct incoming "
        "beam context; no beam file supplied and LLM parser unavailable."
    )


def _save_artifact(run: Run, filename: str, payload) -> None:
    """Write one artifact; payload is str or JSON-serializable."""
    run_dir = _runs_dir / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / filename
    if isinstance(payload, str):
        path.write_text(payload)
    else:
        path.write_text(json.dumps(payload, indent=2))


def _save_stage_artifact(run: Run, stage_id: str, filename: str, payload) -> None:
    """Write one per-stage artifact under ``runs/<run_id>/stages/<stage_id>/``.

    Rejects ``stage_id`` or ``filename`` containing path-traversal characters
    (``..``, ``/``, ``\\``) or absolute paths so a mis-formed stage id from
    an LLM plan (unlikely — StageSpec's validator rules that out — but
    defensive) can never escape the run directory.
    """
    for label, part in (("stage_id", stage_id), ("filename", filename)):
        if not part:
            raise ValueError(f"empty {label}")
        if ".." in part or "/" in part or "\\" in part:
            raise ValueError(f"{label}={part!r} contains a path-traversal character")
        if part.startswith((".", "-")) and label == "filename":
            # Hidden files or option-like names would be surprising here.
            raise ValueError(f"filename={part!r} may not start with '.' or '-'")
    stage_dir = _runs_dir / run.run_id / "stages" / stage_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / filename
    if isinstance(payload, str):
        path.write_text(payload)
    else:
        path.write_text(json.dumps(payload, indent=2))


# Quality thresholds for the honest success signal. "ok" requires BOTH
# meaningful BO improvement AND targets within tolerance; anything that
# falls short of either is "partial" so users (and the autonomous loop
# in V3) can tell "we got there" from "we tried but didn't get there."
_MIN_IMPROVEMENT_FRACTION = 0.05
_BETA_REL_TOLERANCE = 0.20
_ALPHA_ABS_TOLERANCE = 0.20
_CHROMATICITY_ABS_TOLERANCE = 0.5


def _evaluate_run_quality(run: "Run", error: str | None) -> tuple[str, str]:
    """Return (status, reason) for the result-quality contract.

    Status taxonomy: failed > infeasible > incomplete > partial > ok. "ok" is
    reserved for runs that meaningfully improved the seed AND landed within
    tolerance of the requested targets (when targets exist); everything in
    between is "partial".
    """
    if error is not None:
        return "failed", error
    if run.sparse_verdict is not None and not run.sparse_verdict.feasible:
        return "infeasible", run.sparse_verdict.reason or "verdict marked infeasible"
    if run.optimization_result is None:
        return "incomplete", "optimization step did not run"
    opt = run.optimization_result
    if opt.status != "ok" or opt.best_loss is None:
        return "failed", opt.error or "optimization returned no best loss"

    initial = opt.initial_loss or 0.0
    best = opt.best_loss
    improvement = (initial - best) / max(abs(initial), 1.0e-9) if initial > 0 else 0.0

    # Per-objective regression check: even when the recommended point has a
    # better Chebyshev distance overall, the picker can sit on the front in a
    # spot where one objective got materially worse than the seed. Catch that
    # honestly rather than calling it a clean win.
    regressed: list[str] = []
    if opt.initial_losses and opt.best_losses:
        for name in opt.objective_names:
            seed_val = opt.initial_losses.get(name)
            best_val = opt.best_losses.get(name)
            if seed_val is None or best_val is None:
                continue
            delta = best_val - seed_val
            denom = max(abs(seed_val), 1.0e-9)
            if delta / denom > _MIN_IMPROVEMENT_FRACTION:
                regressed.append(
                    f"{name}: {seed_val:.3g} → {best_val:.3g} "
                    f"(+{delta / denom * 100:.0f}%)"
                )

    tuned_out = run.tuned_simulation.outgoing if run.tuned_simulation else None
    misses: list[str] = []
    program = run.objective_program
    targets = program.expected_targets if program is not None else None
    if targets and tuned_out is not None:
        # Template-composed programs expose the per-key target; check
        # β/α/ξ residuals against tolerance without needing typed classes.
        chrom = run.tuned_chromaticity
        for key, target in targets.items():
            if key == "beta_x_match" and abs(tuned_out.beta_x_m - target) / max(
                abs(target), 1e-9
            ) > _BETA_REL_TOLERANCE:
                misses.append(
                    f"β_x={tuned_out.beta_x_m:.3g} vs target {target:.3g}"
                )
            elif key == "beta_y_match" and abs(tuned_out.beta_y_m - target) / max(
                abs(target), 1e-9
            ) > _BETA_REL_TOLERANCE:
                misses.append(
                    f"β_y={tuned_out.beta_y_m:.3g} vs target {target:.3g}"
                )
            elif key == "alpha_x_match" and abs(tuned_out.alpha_x - target) > _ALPHA_ABS_TOLERANCE:
                misses.append(
                    f"α_x={tuned_out.alpha_x:+.3g} vs target {target:+.3g}"
                )
            elif key == "alpha_y_match" and abs(tuned_out.alpha_y - target) > _ALPHA_ABS_TOLERANCE:
                misses.append(
                    f"α_y={tuned_out.alpha_y:+.3g} vs target {target:+.3g}"
                )
            elif key == "chrom_x_match" and chrom is not None and chrom.well_defined and chrom.xi_x is not None:
                if abs(chrom.xi_x - target) > _CHROMATICITY_ABS_TOLERANCE:
                    misses.append(
                        f"ξ_x={chrom.xi_x:+.3g} vs target {target:+.3g}"
                    )
            elif key == "chrom_y_match" and chrom is not None and chrom.well_defined and chrom.xi_y is not None:
                if abs(chrom.xi_y - target) > _CHROMATICITY_ABS_TOLERANCE:
                    misses.append(
                        f"ξ_y={chrom.xi_y:+.3g} vs target {target:+.3g}"
                    )

    if improvement < _MIN_IMPROVEMENT_FRACTION:
        return (
            "partial",
            f"BO improvement {improvement * 100:.1f}% < "
            f"{_MIN_IMPROVEMENT_FRACTION * 100:.0f}% threshold; "
            "optimizer returned the planner seed",
        )
    if regressed:
        return (
            "partial",
            "objective regressed past tolerance: " + "; ".join(regressed),
        )
    if misses:
        return "partial", "targets missed: " + "; ".join(misses)
    # `targets` is populated only for template-composed programs; LLM
    # programs bake targets into source and we can't compare structurally.
    # Treat the "no target dict" case as an unqualified OK — the BO
    # improvement is the only signal we have.
    has_scoreable = bool(
        run.optimization_result is not None
        and SCORABLE_MATCH_KEYS & set(run.optimization_result.objective_names or [])
    )
    if not has_scoreable:
        return (
            "ok",
            f"BO improved loss by {improvement * 100:.1f}% (no target specified)",
        )
    return (
        "ok",
        f"BO improved loss by {improvement * 100:.1f}% and tuned outputs hit all targets",
    )


def _finalize_run(run: Run, error: str | None) -> None:
    """Write the result.json index that /api/runs reads."""
    # Parse-only drafts (no user confirmation) are not persisted.
    if run.confirmed_requirements is None:
        return
    artifacts: dict[str, str] = {"prompt": "prompt.txt"}
    if (_runs_dir / run.run_id / "requirements.json").exists():
        artifacts["requirements"] = "requirements.json"
    if run.lattice_design is not None:
        artifacts["lattice"] = "lattice.json"
    if run.simulation_result is not None:
        artifacts["simulation"] = "simulation.json"
    if run.optimization_problem is not None:
        artifacts["optimization_problem"] = "optimization_problem.json"
    if run.sparse_eval_result is not None:
        artifacts["sparse_eval"] = "sparse_eval.json"
    if run.sparse_verdict is not None:
        artifacts["sparse_verdict"] = "sparse_verdict.json"
    if run.retry_history:
        artifacts["retries"] = "retries.json"
    if run.optimization_result is not None:
        artifacts["optimization"] = "optimization.json"
    if run.tuned_lattice is not None:
        artifacts["best_solution"] = "best_solution.json"
    if (_runs_dir / run.run_id / "report.json").exists():
        artifacts["report"] = "report.json"
        artifacts["report_md"] = "report.md"

    status, quality_reason = _evaluate_run_quality(run, error)

    opt_result = run.optimization_result
    best_loss = opt_result.best_loss if opt_result else None
    objective_names = list(opt_result.objective_names) if opt_result else []
    best_losses = (
        dict(opt_result.best_losses) if opt_result and opt_result.best_losses else None
    )
    summary = {
        "id": run.run_id,
        "name": run.report_name or run.run_id,
        "status": status,
        "quality_reason": quality_reason,
        # Persistent V3 hook: a "partial" run is exactly the case where the
        # autonomous outer loop should try again with new planner context.
        # V2 surfaces this; V3 consumes it.
        "replan_recommended": status == "partial",
        "best_loss": best_loss,
        "objective_names": objective_names,
        "best_losses": best_losses,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "prompt": run.prompt,
        "error": error,
        "artifacts": artifacts,
        "attempts": len(run.retry_history) + 1,
    }
    # stage_ids only appears for orchestrator runs — legacy/single-stage
    # runs omit the key so the read-shim in /api/run correctly falls back
    # to the synthetic 'legacy' bundle.
    if run.stage_ids:
        summary["stage_ids"] = list(run.stage_ids)
    _save_artifact(run, "result.json", summary)


def _parse_step(
    run: Run,
    beam: BeamInput | None = None,
    beam_summary: str | None = None,
    lattice: LatticeDesign | None = None,
    lattice_summary: str | None = None,
) -> None:
    """Run the parser: LLM path with beam/lattice context when available,
    deterministic fallback when the LLM path is unavailable or errors.

    Post-D unified-parser contract: this step ALWAYS runs (no more
    fast-path skip). When ``beam`` is loaded from an uploaded file, the
    file's beam data is authoritative and overlays whatever the LLM
    emitted for ``incoming`` — the file wins on beam physics so the LLM
    can't accidentally invent placeholder Twiss values that disagree
    with what BO actually simulates against.

    The LLM path fails-open to :func:`_deterministic_requirements_from_context`
    on any of: config resolution error (LLM env vars unset or resolver
    monkeypatched to raise as in fast-path E2E tests), LLM API error,
    JSON parse error, ParsedRequirements validation error. The fallback
    requires a beam file — a run with no beam file AND no working LLM
    parser cannot proceed and surfaces a clear error rather than
    fabricating a beam.
    """
    run.push("step", {"step": "step-parser", "status": "running"})
    run.push("thinking", {"active": True, "step": "step-parser"})
    mode = "llm"
    fallback_reason: str | None = None
    requirements: ParsedRequirements | None = None
    try:
        try:
            config = resolve_report_llm_config()
        except Exception as exc:
            mode = "deterministic"
            fallback_reason = f"LLM config unavailable: {exc}"
        else:
            try:
                requirements = parse_requirements(
                    run.prompt,
                    config,
                    beam_summary=beam_summary,
                    lattice_summary=lattice_summary,
                )
            except Exception as exc:
                mode = "deterministic"
                fallback_reason = f"LLM parser failed: {exc}"
        if requirements is None:
            # Deterministic-fallback path — raises RuntimeError when no
            # beam file is present, letting `_run_pipeline`'s outer
            # try/except surface it as a normal pipeline error.
            requirements = _deterministic_requirements_from_context(
                run, beam, lattice
            )
    finally:
        run.push("thinking", {"active": False, "step": "step-parser"})
    if beam is not None:
        # Beam file is authoritative for `incoming`. Overlay unconditionally
        # so an LLM-emitted stub or hallucinated Twiss values can't disagree
        # with what BO actually simulates against.
        requirements = requirements.model_copy(
            update={"incoming": BeamDescription(beam=beam)}
        )
        # Also thread the beam-file provenance into notes if the parser
        # didn't already include it — the frontend surfaces this.
        existing_beam_note = requirements.notes.beam or ""
        provenance = f"Beam file: {run.beam_file_path}"
        if provenance not in existing_beam_note:
            merged_note = (
                f"{existing_beam_note}\n{provenance}".strip()
                if existing_beam_note
                else provenance
            )
            requirements = requirements.model_copy(
                update={
                    "notes": requirements.notes.model_copy(
                        update={"beam": merged_note}
                    )
                }
            )
    run.parsed_requirements = requirements
    _save_artifact(run, "requirements.json", requirements.model_dump(mode="json"))
    done_payload: dict[str, object] = {
        "step": "step-parser",
        "status": "done",
        "mode": mode,
    }
    if fallback_reason is not None:
        done_payload["fallback_reason"] = fallback_reason
    run.push("step", done_payload)
    run.push("section", {"id": "sec-requirements"})
    run.push("requirements", requirements.model_dump(mode="json"))


def _design_step(run: Run) -> None:
    assert run.confirmed_requirements is not None
    run.push("step", {"step": "step-planner", "status": "running"})
    run.push("thinking", {"active": True, "step": "step-planner"})
    try:
        config = resolve_report_llm_config()
        design, remaining_violations = design_lattice_with_constraint_retry(
            run.confirmed_requirements,
            config,
            prior_attempts=run.retry_history or None,
        )
    finally:
        run.push("thinking", {"active": False, "step": "step-planner"})
    design = augment_lattice_units(
        beam_for_pipeline(run.confirmed_requirements), design
    )
    run.lattice_design = design
    _save_artifact(run, "lattice.json", design.model_dump(mode="json"))
    run.push("step", {"step": "step-planner", "status": "done"})


def _design_from_lattice_file(run: Run) -> bool:
    """Skip the LLM planner: parse the user's .lte, simulate once, sparse-eval.

    Called from `_design_loop` when `run.lattice_file_path` is set. No retries
    — a user-supplied lattice is treated as authoritative. Returns True iff
    the lattice tracks and the sparse-eval pass produced a usable result.
    """
    assert run.confirmed_requirements is not None
    assert run.lattice_file_path is not None

    try:
        text = Path(run.lattice_file_path).read_text()
        parsed = parse_lte(text)
    except (OSError, LteParseError) as exc:
        run.push("step", {"step": "step-planner", "status": "error"})
        run.push(
            "error_msg",
            {"message": f"failed to parse {run.lattice_file_path!r}: {exc}"},
        )
        return False

    design = augment_lattice_units(
        beam_for_pipeline(run.confirmed_requirements), parsed.lattice
    )
    run.lattice_design = design
    _save_artifact(run, "lattice.json", design.model_dump(mode="json"))
    # No LLM planner call at all on this path — emit `skipped` (not
    # `running` → `done`) so consumers can grey the section out truthfully.
    run.push(
        "step",
        {
            "step": "step-planner",
            "status": "skipped",
            "reason": "lattice supplied by file",
            "path": run.lattice_file_path,
        },
    )

    _simulation_step(run)
    sim_ok = run.simulation_result is not None and run.simulation_result.status == "ok"
    if not sim_ok:
        # User's own design doesn't track; surface but don't retry.
        return False

    # Sparse-eval still runs so we get an OptimizationProblem + a baseline
    # loss the optimizer downstream can pick up from — but skip the LLM
    # judge, since we're not deciding whether to try a different topology.
    return _run_sparse_pass(run)


def _design_loop(run: Run) -> bool:
    """Run design → simulate → preeval until the verdict LLM declares done or
    the no-improvement / max-retries ceiling is hit. Returns True iff the loop
    ended with a feasible winner."""
    # Fast path: user supplied a .lte file. Their lattice is authoritative;
    # skip the LLM planner and its retry loop entirely.
    if run.lattice_file_path is not None:
        return _design_from_lattice_file(run)
    max_attempts = run.max_retries + 1
    no_improvement_streak = 0
    try:
        for attempt in range(1, max_attempts + 1):
            if run.stop_event.is_set():
                return _finalize_winner(run)
            if attempt > 1:
                prior = run.retry_history[-1]
                run.push(
                    "retry_attempting",
                    {
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "prior": prior.model_dump(mode="json"),
                    },
                )
                run.optimization_problem = None
                run.sparse_eval_result = None
                run.sparse_verdict = None
            _design_step(run)
            _simulation_step(run)

            sim_ok = (
                run.simulation_result is not None
                and run.simulation_result.status == "ok"
            )
            if not sim_ok:
                _record_attempt(
                    run,
                    attempt,
                    was_feasible=False,
                    sim_status="failed",
                    reason="Simulation failed — beam diverged or topology unstable.",
                    confidence=None,
                    sparse_best_loss=None,
                )
                _update_best_if_better(run, attempt, sparse_loss=None)
                no_improvement_streak += 1
                if no_improvement_streak >= run.max_no_improvement_streak:
                    return _finalize_winner(run)
                if attempt < max_attempts and not run.stop_event.is_set():
                    run.push("step", {"step": "step-preeval", "status": "skipped"})
                    continue
                return _finalize_winner(run)

            if not _run_sparse_pass(run):
                return _finalize_winner(run)

            sparse = run.sparse_eval_result
            sparse_loss = sparse.best_loss if sparse is not None else None

            # Skip the LLM judge when this attempt clearly can't win — saves a
            # call on an obvious loser without removing it from the candidate
            # history.
            best_before = run.best_sparse_loss
            if _is_contender(sparse_loss, best_before):
                verdict = _judge_via_llm(run)
                if verdict is None:
                    # Judge LLM failed (timeout, rate limit, malformed JSON).
                    # Synthesize a placeholder verdict so this attempt is still
                    # recorded and the loop continues to the next planner try
                    # instead of bailing on one transient error.
                    verdict = SparseVerdict(
                        feasible=True,
                        reason=(
                            f"Verdict LLM call failed for sparse loss "
                            f"{sparse_loss:.3g}; treating as feasible-unknown "
                            "and continuing to the next attempt."
                        ),
                        confidence="low",
                        should_retry=True,
                    )
                _record_verdict_and_pushes(run, verdict)
            else:
                ratio = sparse_loss / best_before if best_before else float("inf")
                verdict = SparseVerdict(
                    feasible=False,
                    reason=(
                        f"Sparse loss {sparse_loss:.3g} is {ratio:.1f}× the "
                        f"best-so-far ({best_before:.3g}); judge LLM skipped to "
                        "save budget on a clearly-worse attempt."
                    ),
                    confidence="high",
                    should_retry=True,
                )
                _record_verdict_and_pushes(run, verdict)

            improved = _update_best_if_better(run, attempt, sparse_loss)
            _record_attempt(
                run,
                attempt,
                was_feasible=verdict.feasible,
                sim_status="ok",
                reason=verdict.reason,
                confidence=verdict.confidence,
                sparse_best_loss=sparse_loss,
            )

            if improved:
                no_improvement_streak = 0
            else:
                no_improvement_streak += 1
            if no_improvement_streak >= run.max_no_improvement_streak:
                return _finalize_winner(run)

            keep_looking = verdict.should_retry
            if not keep_looking:
                return _finalize_winner(run)
            if attempt >= max_attempts or run.stop_event.is_set():
                return _finalize_winner(run)
    finally:
        # On exception mid-iteration the loop never reaches _finalize_winner;
        # without this push the UI would be stuck on "Attempt N of 25".
        if not getattr(run, "_history_finalized", False):
            _persist_retry_history(run)
            if run.retry_history:
                run.push(
                    "candidate_history_final",
                    {
                        "candidates": [
                            a.model_dump(mode="json") for a in run.retry_history
                        ],
                        "winner_attempt_index": run.best_attempt_index,
                    },
                )
            run._history_finalized = True
    return _finalize_winner(run)


def _record_attempt(
    run: Run,
    attempt: int,
    *,
    was_feasible: bool,
    sim_status: str,
    reason: str,
    confidence: str | None,
    sparse_best_loss: float | None,
) -> None:
    assert run.lattice_design is not None
    run.retry_history.append(
        RetryAttempt(
            attempt_index=attempt,
            lattice=run.lattice_design,
            sim_status=sim_status,
            verdict_reason=reason,
            verdict_confidence=confidence,
            was_feasible=was_feasible,
            sparse_best_loss=sparse_best_loss,
        )
    )


def _update_best_if_better(run: Run, attempt: int, sparse_loss: float | None) -> bool:
    """Track the best attempt across the loop. Returns True iff this attempt
    became the new winner.

    Preference order: feasible always beats infeasible (a feasible design that
    scored badly is more useful downstream than a tightly-converged infeasible
    one); within the same feasibility class, lower sparse_loss wins.
    """
    if run.lattice_design is None:
        return False
    new_feasible = run.sparse_verdict is not None and run.sparse_verdict.feasible
    cur_feasible = (
        run.best_sparse_verdict is not None and run.best_sparse_verdict.feasible
    )

    if run.best_lattice is None:
        should_update = True
    elif new_feasible and not cur_feasible:
        should_update = True
    elif (not new_feasible) and cur_feasible:
        should_update = False
    else:
        if sparse_loss is None:
            should_update = False
        elif run.best_sparse_loss is None or sparse_loss < run.best_sparse_loss:
            should_update = True
        else:
            should_update = False

    if should_update:
        run.best_lattice = run.lattice_design
        run.best_simulation = run.simulation_result
        run.best_sparse_result = run.sparse_eval_result
        run.best_sparse_verdict = run.sparse_verdict
        run.best_sparse_loss = sparse_loss
        run.best_attempt_index = attempt
    return should_update


def _finalize_winner(run: Run) -> bool:
    """Promote the winning lattice/simulation/sparse data to active state and
    persist the candidate history. Returns True iff the winner is a feasible
    lattice ready for full optimization."""
    _persist_retry_history(run)
    if run.retry_history:
        run.push(
            "candidate_history_final",
            {
                "candidates": [a.model_dump(mode="json") for a in run.retry_history],
                "winner_attempt_index": run.best_attempt_index,
            },
        )
    run._history_finalized = True
    if run.best_lattice is None:
        _mark_downstream_skipped(run)
        return False
    winner_changed = run.lattice_design is not run.best_lattice
    if winner_changed:
        run.lattice_design = run.best_lattice
        run.simulation_result = run.best_simulation
        run.sparse_eval_result = run.best_sparse_result
        run.sparse_verdict = run.best_sparse_verdict
        _save_artifact(run, "lattice.json", run.best_lattice.model_dump(mode="json"))
        if run.best_simulation is not None:
            _save_artifact(
                run,
                "simulation.json",
                run.best_simulation.model_dump(mode="json"),
            )
        if run.best_sparse_result is not None:
            _save_artifact(
                run,
                "sparse_eval.json",
                run.best_sparse_result.model_dump(mode="json"),
            )
        if run.best_sparse_verdict is not None:
            _save_artifact(
                run,
                "sparse_verdict.json",
                run.best_sparse_verdict.model_dump(mode="json"),
            )
    run.push(
        "winner_selected",
        {
            "attempt_index": run.best_attempt_index,
            "sparse_best_loss": run.best_sparse_loss,
        },
    )
    # The Beamline Layout shows the chosen design, not the latest attempt, so
    # we reveal it only once the winner is known.
    run.push("section", {"id": "sec-lattice"})
    run.push("lattice", run.best_lattice.model_dump(mode="json"))
    if winner_changed and run.best_simulation is not None:
        run.push("simulation", run.best_simulation.model_dump(mode="json"))
    if (
        winner_changed
        and run.best_sparse_result is not None
        and run.best_sparse_verdict is not None
    ):
        run.push(
            "preeval_done",
            {
                "sparse_result": run.best_sparse_result.model_dump(mode="json"),
                "verdict": run.best_sparse_verdict.model_dump(mode="json"),
            },
        )
    # Rebuild the optimization problem against the winning lattice; otherwise
    # variable names reference the last-iterated lattice and apply_parameters
    # writes to non-existent magnets.
    if run.lattice_design is not None and run.confirmed_requirements is not None:
        try:
            problem = build_optimization_problem(
                run.lattice_design,
                run.confirmed_requirements,
                user_variables=run.user_variables,
                typed_objectives=run.typed_objectives,
                objective_program=run.objective_program,
            )
            # A user-declared VOCS is authoritative — don't prune knobs the
            # user explicitly asked to tune, even if the seed simulation
            # showed them dead.
            if run.simulation_result is not None and not run.user_variables:
                problem = prune_nondispersive_sextupoles(
                    problem, run.lattice_design, run.simulation_result
                )
            run.optimization_problem = problem
            _save_artifact(
                run,
                "optimization_problem.json",
                run.optimization_problem.model_dump(mode="json"),
            )
            run.push(
                "optimization_problem",
                run.optimization_problem.model_dump(mode="json"),
            )
        except ValueError:
            run.optimization_problem = None
    is_feasible_winner = (
        run.best_sparse_verdict is not None and run.best_sparse_verdict.feasible
    )
    if not is_feasible_winner:
        _mark_downstream_skipped(run)
    return is_feasible_winner


def _persist_retry_history(run: Run) -> None:
    if not run.retry_history:
        return
    _save_artifact(
        run,
        "retries.json",
        [a.model_dump(mode="json") for a in run.retry_history],
    )


def _simulation_step(run: Run) -> None:
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    run.push("step", {"step": "step-sim", "status": "running"})
    result = simulate_design(
        beam_for_pipeline(run.confirmed_requirements),
        run.lattice_design,
        seed=run.seed,
        **_backend_kwargs_for_run(run),
    )
    run.simulation_result = result
    _save_artifact(run, "simulation.json", result.model_dump(mode="json"))
    if result.status == "ok":
        run.push("step", {"step": "step-sim", "status": "done"})
    else:
        run.push("step", {"step": "step-sim", "status": "error"})
    run.push("section", {"id": "sec-simulation"})
    run.push("simulation", result.model_dump(mode="json"))


def _run_sparse_pass(run: Run) -> bool:
    """Build the optimization problem and run 5 quick evaluations. Returns
    True iff downstream got a usable sparse_eval_result."""
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    if run.simulation_result is None or run.simulation_result.status != "ok":
        run.push("step", {"step": "step-preeval", "status": "skipped"})
        return False
    try:
        problem = build_optimization_problem(
            run.lattice_design,
            run.confirmed_requirements,
            user_variables=run.user_variables,
            typed_objectives=run.typed_objectives,
            objective_program=run.objective_program,
        )
    except ValueError as exc:
        run.push("step", {"step": "step-preeval", "status": "skipped"})
        run.push("preeval_skipped", {"reason": str(exc)})
        return False
    # Drop sextupoles with zero chromatic kick by construction (placed outside
    # any dispersive region) so Xopt doesn't waste evals on dead variables.
    # Skip when the user declared the variable set — pruning a knob the user
    # asked for would silently ignore their declaration.
    if run.simulation_result is not None and not run.user_variables:
        problem = prune_nondispersive_sextupoles(
            problem, run.lattice_design, run.simulation_result
        )
        if problem.variables_skipped:
            run.push(
                "variables_skipped",
                {"skipped": problem.variables_skipped},
            )
    run.optimization_problem = problem
    _save_artifact(run, "optimization_problem.json", problem.model_dump(mode="json"))

    run.push("step", {"step": "step-preeval", "status": "running"})
    run.push("section", {"id": "sec-preeval"})
    run.push("optimization_problem", problem.model_dump(mode="json"))

    def on_iter(event: dict) -> None:
        run.push("sparse_eval_iter", event)

    sparse = run_optimization(
        problem=problem,
        beam=beam_for_pipeline(run.confirmed_requirements),
        lattice=run.lattice_design,
        requirements=run.confirmed_requirements,
        objective_program=_program_kwarg_for(run, problem),
        on_iteration=on_iter,
        random_evaluations=5,
        bayes_evaluations=0,
        seed=run.seed,
        stop_event=run.stop_event,
        **_backend_kwargs_for_run(run),
    )
    run.sparse_eval_result = sparse
    _save_artifact(run, "sparse_eval.json", sparse.model_dump(mode="json"))

    if run.stop_event.is_set():
        run.push("step", {"step": "step-preeval", "status": "error"})
        return False
    return True


def _judge_via_llm(run: Run) -> SparseVerdict | None:
    """Call the LLM judge with the current sparse_eval_result; returns None on
    judge error."""
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    assert run.sparse_eval_result is not None
    chrom = _maybe_compute_chromaticity(run)
    run.chromaticity = chrom
    if chrom is not None:
        run.push("chromaticity", chrom.model_dump(mode="json"))
    run.push("thinking", {"active": True, "step": "step-preeval"})
    try:
        config = resolve_report_llm_config()
        verdict = judge_sparse_eval(
            requirements=run.confirmed_requirements,
            lattice=run.lattice_design,
            sparse_result=run.sparse_eval_result,
            config=config,
            chromaticity=chrom,
        )
    except Exception as exc:
        run.push("step", {"step": "step-preeval", "status": "error"})
        run.push("preeval_error", {"message": str(exc)})
        return None
    finally:
        run.push("thinking", {"active": False, "step": "step-preeval"})
    return verdict


def _maybe_compute_chromaticity(run: Run) -> Chromaticity | None:
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    has_chrom_target = any(
        isinstance(o, ChromaticityMatch)
        for o in (
            run.typed_objectives
            or transform_objectives_regex(run.confirmed_requirements)
        )
    )
    has_sext = any(el.kind == "sextupole" for el in run.lattice_design.elements)
    if not has_chrom_target and not has_sext:
        return None
    try:
        return compute_chromaticity(
            run.confirmed_requirements, run.lattice_design, seed=run.seed
        )
    except Exception:
        # Advisory context for the verdict LLM; never crash the pipeline.
        return None


def _is_contender(sparse_loss: float | None, best_so_far: float | None) -> bool:
    """True when this attempt is worth asking the LLM about: no baseline yet,
    or sparse loss is within 20% of the best-so-far."""
    if best_so_far is None:
        return True
    if sparse_loss is None:
        return False
    return sparse_loss <= 1.2 * best_so_far


def _record_verdict_and_pushes(run: Run, verdict: SparseVerdict) -> None:
    assert run.sparse_eval_result is not None
    run.sparse_verdict = verdict
    _save_artifact(run, "sparse_verdict.json", verdict.model_dump(mode="json"))
    run.push(
        "preeval_done",
        {
            "sparse_result": run.sparse_eval_result.model_dump(mode="json"),
            "verdict": verdict.model_dump(mode="json"),
        },
    )
    if verdict.feasible:
        run.push("step", {"step": "step-preeval", "status": "done"})
    else:
        run.push("step", {"step": "step-preeval", "status": "warning"})


def _sparse_eval_step(run: Run) -> bool:
    """Test-only wrapper: sparse pass + LLM judge. The design loop calls the
    two halves directly so it can skip the judge on non-contender attempts."""
    if not _run_sparse_pass(run):
        return False
    verdict = _judge_via_llm(run)
    if verdict is None:
        return False
    _record_verdict_and_pushes(run, verdict)
    return True


_AUTONOMOUS_MODES: frozenset[str] = frozenset({"hpc"})


def _mode_is_autonomous(config: RunConfig) -> bool:
    """True when the pipeline should skip human-in-the-loop gates.
    RunConfig canonicalises the legacy ``prod`` alias to ``hpc`` at
    construction time, so this just checks membership in one set.
    """
    return config.mode in _AUTONOMOUS_MODES


def _mark_downstream_skipped(run: Run) -> None:
    for step in ("step-budget", "step-optimizer", "step-best"):
        run.push("step", {"step": step, "status": "skipped"})


def _budget_step(run: Run) -> bool:
    """Set the optimization budget for the run.

    In ``dev`` / ``test`` mode this blocks on ``/api/set_budget`` so a
    human at the terminal can review the AI's suggestion. In ``hpc`` /
    ``prod`` mode the pipeline is unattended (no browser is watching a
    days-long cluster run), so we auto-adopt the suggested value and
    emit the same events with ``autonomous: True`` so the frontend can
    render a read-only "AI chose N" instead of an input field.
    ``/api/set_budget`` is retained for CLI/API callers that want to
    override the value in either mode.
    """
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    if run.simulation_result is None or run.simulation_result.status != "ok":
        run.push("step", {"step": "step-budget", "status": "skipped"})
        run.push("step", {"step": "step-optimizer", "status": "skipped"})
        return False
    problem = run.optimization_problem
    if problem is None:
        try:
            problem = build_optimization_problem(
                run.lattice_design,
                run.confirmed_requirements,
                user_variables=run.user_variables,
                typed_objectives=run.typed_objectives,
                objective_program=run.objective_program,
            )
        except ValueError as exc:
            run.push("step", {"step": "step-budget", "status": "skipped"})
            run.push("step", {"step": "step-optimizer", "status": "skipped"})
            run.push("optimization_skipped", {"reason": str(exc)})
            return False
        run.optimization_problem = problem
        _save_artifact(
            run, "optimization_problem.json", problem.model_dump(mode="json")
        )
    cap = max_budget(run.config)
    parsed = run.confirmed_requirements.optimization_budget
    suggested = parsed if parsed is not None else suggest_budget(problem)
    # Clamp so the suggestion can't exceed the mode cap — an LLM that
    # recommends 5000 evaluations in test mode would otherwise
    # immediately fail /api/set_budget or blow past the test budget.
    suggested = min(suggested, cap)
    autonomous = _mode_is_autonomous(run.config)
    run.push("step", {"step": "step-budget", "status": "running"})
    run.push("section", {"id": "sec-opt-budget"})
    run.push(
        "budget_pending",
        {
            "suggested": suggested,
            "parsed_from_prompt": parsed,
            "num_variables": len(problem.variables),
            "objective_description": problem.objective_description,
            "max_budget": cap,
            "run_mode": run.config.mode,
            "autonomous": autonomous,
        },
    )
    if not autonomous:
        while not run.stop_event.is_set():
            if run.budget_event.wait(timeout=0.5):
                break
        if run.stop_event.is_set():
            run.push("step", {"step": "step-budget", "status": "error"})
            return False
    if run.budget_value is None:
        run.budget_value = suggested
    run.push("step", {"step": "step-budget", "status": "done"})
    run.push("budget_set", {"budget": run.budget_value})
    return True


def _optimization_step(run: Run) -> None:
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    assert run.optimization_problem is not None
    assert run.budget_value is not None
    problem = run.optimization_problem
    random_n, bayes_n = split_budget(run.budget_value)
    run.push("step", {"step": "step-optimizer", "status": "running"})
    run.push("section", {"id": "sec-optimization"})
    run.push("optimization_problem", problem.model_dump(mode="json"))

    def on_iteration(event: dict) -> None:
        run.push("optimization_iter", event)

    result = run_optimization(
        problem=problem,
        beam=beam_for_pipeline(run.confirmed_requirements),
        lattice=run.lattice_design,
        requirements=run.confirmed_requirements,
        objective_program=_program_kwarg_for(run, problem),
        on_iteration=on_iteration,
        random_evaluations=random_n,
        bayes_evaluations=bayes_n,
        seed=run.seed,
        stop_event=run.stop_event,
        **_backend_kwargs_for_run(run),
    )
    run.optimization_result = result
    _save_artifact(run, "optimization.json", result.model_dump(mode="json"))
    if result.status == "ok":
        run.push("step", {"step": "step-optimizer", "status": "done"})
    else:
        run.push("step", {"step": "step-optimizer", "status": "error"})
    run.push("optimization", result.model_dump(mode="json"))
    if result.status == "ok" and result.best_params:
        _emit_best_solution(run, result)
        _verification_step(run)


def _stages_step(run: Run) -> None:
    """Multi-stage orchestrator entry: derive a StagePlan and drive each
    stage in order, feeding tuned lattices forward.

    Falls back to :func:`_optimization_step` when :func:`derive_stage_plan`
    returns None (no scorable objectives) so the "empty/free-text-only"
    edge case keeps the single-stage code path.

    Emits the existing outer ``step-optimizer`` running/done frame so the
    current frontend (which keys off step-optimizer) keeps working
    unchanged; per-stage ``step-stage-<idx>`` events are also emitted for
    the accordion UI that lands in commit 5. Terminal-stage artifacts
    (``optimization.json``, ``optimization_problem.json``) are written at
    the top level so single-stage runs stay byte-identical to the legacy
    _optimization_step output.
    """
    assert run.confirmed_requirements is not None
    assert run.lattice_design is not None
    assert run.typed_objectives is not None
    assert run.optimization_problem is not None
    assert run.budget_value is not None

    plan = derive_stage_plan(
        run.confirmed_requirements,
        run.typed_objectives,
        lattice=run.lattice_design,
    )
    if plan is None:
        # No scorable objectives — fall back to the legacy single-stage
        # path. _optimization_step handles the same "MinimizeFinalBeta
        # injection" via typed_objectives, so behavior is preserved.
        _optimization_step(run)
        return

    run.stage_plan = plan
    run.stage_ids = [s.id for s in plan.stages]
    random_n, bayes_n = split_budget(run.budget_value)
    run.push("step", {"step": "step-optimizer", "status": "running"})
    run.push("section", {"id": "sec-optimization"})
    # Persist the plan JSON at top level so past-run replay can enumerate
    # the stages, and pre-write each stage's spec.json so an early kill
    # still leaves a discoverable per-stage layout on disk.
    _save_artifact(run, "stage_plan.json", plan.model_dump(mode="json"))
    for spec in plan.stages:
        _save_stage_artifact(run, spec.id, "spec.json", spec.model_dump(mode="json"))

    def _on_event(event: dict) -> None:
        # Fan out per-stage events over SSE. Frontend accordion (commit 5)
        # consumes these; today they're harmless dead events for the
        # current frontend.
        kind = event["event"]
        stage_id = event["stage_id"]
        stage_index = event["stage_index"]
        payload = event["payload"]
        if kind == "stage_started":
            run.push(
                "step",
                {
                    "step": f"step-stage-{stage_index + 1}",
                    "status": "running",
                    "stage_id": stage_id,
                    "spec": payload["spec"],
                },
            )
            # Mirror the current optimization_problem event so existing
            # sec-optimization renders the per-stage problem too.
            run.push("stage_started", event)
        elif kind == "stage_program":
            # Persist the per-stage ObjectiveProgram as a stage artifact so
            # past-run replay / the reporter can surface WHICH residual
            # formula this stage ran against — parallel to the top-level
            # objective_program.json written for the whole run. Forward the
            # event so the frontend accordion can render the LLM's stage-
            # scoped rationale beside the iteration chart.
            _save_stage_artifact(
                run,
                stage_id,
                "objective_program.json",
                {
                    "name": payload.get("program_name"),
                    "source": payload.get("program_source"),
                    "rationale": payload.get("program_rationale"),
                },
            )
            run.push("stage_program", event)
        elif kind == "stage_iter":
            # Forward each iteration under the legacy event name so the
            # current chart keeps updating; also emit a stage-tagged
            # event for the accordion.
            run.push("optimization_iter", payload)
            run.push("stage_iter", event)
        elif kind == "stage_done":
            _save_stage_artifact(run, stage_id, "result.json", payload["result"])
            run.push(
                "step",
                {
                    "step": f"step-stage-{stage_index + 1}",
                    "status": "done",
                    "stage_id": stage_id,
                },
            )
            run.push("stage_done", event)
        elif kind == "stage_failed":
            _save_stage_artifact(run, stage_id, "result.json", payload["result"])
            run.push(
                "step",
                {
                    "step": f"step-stage-{stage_index + 1}",
                    "status": "error",
                    "stage_id": stage_id,
                    "error": event["payload"].get("error", ""),
                },
            )
            run.push("stage_failed", event)
        elif kind == "stage_aborted":
            # Judge-vetoed stage: optimizer succeeded but the LLM judge
            # voted abort_plan. Persist the full StageResult (status=
            # 'aborted', tuned artifacts populated, verdict attached) and
            # emit a step frame with status='aborted' so the frontend pill
            # reads distinctly from an optimizer failure.
            _save_stage_artifact(run, stage_id, "result.json", payload["result"])
            run.push(
                "step",
                {
                    "step": f"step-stage-{stage_index + 1}",
                    "status": "aborted",
                    "stage_id": stage_id,
                    "reason": event["payload"].get("reason", ""),
                },
            )
            run.push("stage_aborted", event)
        elif kind == "stage_skipped":
            # Skipped stages still land a result.json so the frontend has
            # something to render in the accordion instead of a hole.
            _save_stage_artifact(
                run,
                stage_id,
                "result.json",
                {
                    "stage_id": stage_id,
                    "status": "skipped",
                    "reason": payload.get("reason", ""),
                },
            )
            run.push(
                "step",
                {
                    "step": f"step-stage-{stage_index + 1}",
                    "status": "skipped",
                    "stage_id": stage_id,
                    "reason": event["payload"].get("reason", ""),
                },
            )
            run.push("stage_skipped", event)
        elif kind == "stage_verdict":
            # Judge annotation; the verdict rides on StageResult into
            # result.json via stage_done, so no separate artifact is
            # written. Forward the event only. Step 6 adds an
            # attempt_index field so per-attempt verdicts stay
            # distinguishable in the accordion.
            run.push("stage_verdict", event)
        elif kind == "stage_retry_attempting":
            # Step 6: judge voted retry_same_stage and the orchestrator
            # is about to loop. No artifact written — the previous
            # attempt's data lives in the winning StageResult's
            # prior_attempts once the loop exits. Frontend uses this
            # event to update the accordion pill and reset per-iter
            # buffers.
            run.push("stage_retry_attempting", event)
        elif kind == "stage_redesign_requested":
            # A2b: judge voted next_action=redesign_topology on this
            # stage. The orchestrator's retry loop still ACCEPTS the
            # current attempt (so downstream stages have something to
            # work with if we run out of redesign budget), but bubbles
            # the vote up here so _run_post_confirm's outer loop can
            # re-invoke the planner with the failing lattice + judge
            # reason and re-run stages on a fresh topology. Only the
            # FIRST stage to vote redesign in a given _stages_step pass
            # wins — later stages voting the same way would clobber the
            # first stage's failing_lattice with a further-downstream
            # (potentially tuned-by-frozen-values) lattice that's less
            # informative for the planner.
            if run.pending_redesign_reason is None:
                run.pending_redesign_reason = payload.get("reason") or (
                    "stage judge requested a topology redesign but did not "
                    "supply a reason"
                )
                failing = payload.get("failing_lattice")
                if failing is not None:
                    run.pending_redesign_failing_lattice = (
                        LatticeDesign.model_validate(failing)
                    )
                run.pending_redesign_stage_id = stage_id
            run.push("stage_redesign_requested", event)

    # Step-5 gate: skip the LLM judge on the fast path (both lattice and
    # beam files supplied — invariant "fast path never calls LLM"). Off
    # the fast path, resolve the reporter LLM config; if the resolver
    # itself fails, degrade to the placeholder path rather than aborting
    # the run.
    fast_path = run.lattice_file_path is not None and run.beam_file_path is not None
    stage_runtime = None
    stage_judge_fn = None
    if not fast_path:
        try:
            stage_runtime = resolve_report_llm_config()
            stage_judge_fn = judge_stage_result
        except Exception:
            stage_runtime = None
            stage_judge_fn = None

    stage_results = run_stage_plan(
        plan=plan,
        lattice=run.lattice_design,
        requirements=run.confirmed_requirements,
        typed_objectives=run.typed_objectives,
        on_event=_on_event,
        stop_event=run.stop_event,
        random_evaluations=random_n,
        bayes_evaluations=bayes_n,
        seed=run.seed,
        user_variables=run.user_variables,
        runtime=stage_runtime,
        judge=stage_judge_fn,
        max_stage_retries=max_stage_retries(run.config),
        objective_program=_program_kwarg_for(run, run.optimization_problem),
        coverage_sample=_build_coverage_sample(run, run.optimization_problem),
        **_backend_kwargs_for_run(run),
    )
    run.stage_results = stage_results

    # Find the last stage that produced a real OptimizationResult; that
    # stage's outputs become the top-level artifacts for byte-parity with
    # the pre-orchestrator flow. Iterate in reverse to skip 'skipped'
    # tails and land on the last 'ok' or 'failed' stage that has data.
    terminal: StageResult | None = None
    for r in reversed(stage_results):
        if r.optimization_result is not None:
            terminal = r
            break

    if terminal is None or terminal.status == "failed":
        # No stage produced a usable result; surface as optimizer error and
        # skip best-solution + verification.
        run.push("step", {"step": "step-optimizer", "status": "error"})
        if terminal is not None and terminal.optimization_result is not None:
            run.optimization_result = terminal.optimization_result
            _save_artifact(
                run,
                "optimization.json",
                terminal.optimization_result.model_dump(mode="json"),
            )
            run.push(
                "optimization", terminal.optimization_result.model_dump(mode="json")
            )
        return

    # Success path: terminal has a good OptimizationResult + tuned lattice.
    # Rebuild the terminal stage's optimization_problem so its VOCS lands
    # in optimization_problem.json (top-level, byte-parity).
    stage_objectives = [
        run.typed_objectives[i]
        for i in _terminal_stage_spec(plan, terminal.stage_id).objectives
    ]
    terminal_starting_lattice = _resolve_terminal_starting_lattice(
        plan, terminal.stage_id, run.lattice_design, stage_results
    )
    try:
        terminal_problem = build_optimization_problem(
            terminal_starting_lattice,
            run.confirmed_requirements,
            user_variables=run.user_variables,
            typed_objectives=stage_objectives,
            include_variables=(
                _terminal_stage_spec(plan, terminal.stage_id).variables_include or None
            ),
            exclude_variables=(
                _terminal_stage_spec(plan, terminal.stage_id).variables_exclude or None
            ),
            objective_program=run.objective_program,
        )
        _save_artifact(
            run, "optimization_problem.json", terminal_problem.model_dump(mode="json")
        )
        run.optimization_problem = terminal_problem
    except ValueError:
        # Extremely defensive — the stage already ran through this call
        # once inside the orchestrator, so a raise here would be a race.
        pass

    run.optimization_result = terminal.optimization_result
    _save_artifact(
        run,
        "optimization.json",
        terminal.optimization_result.model_dump(mode="json"),
    )
    run.push("step", {"step": "step-optimizer", "status": "done"})
    run.push("optimization", terminal.optimization_result.model_dump(mode="json"))

    if terminal.optimization_result.best_params:
        _emit_best_solution(
            run,
            terminal.optimization_result,
            lattice=terminal_starting_lattice,
        )
        _verification_step(run)


def _terminal_stage_spec(plan: StagePlan, stage_id: str):
    for s in plan.stages:
        if s.id == stage_id:
            return s
    raise KeyError(f"stage id {stage_id!r} not in plan")


def _resolve_terminal_starting_lattice(
    plan: StagePlan,
    stage_id: str,
    base_lattice: LatticeDesign,
    completed: list[StageResult],
) -> LatticeDesign:
    """Mirror orchestrator._resolve_starting_lattice for the terminal stage
    so best_params (indexed against that stage's starting lattice's
    elements) land on the right magnets when _emit_best_solution's
    apply_parameters fires."""
    stage = _terminal_stage_spec(plan, stage_id)
    if stage.starting_lattice_from is None:
        return base_lattice
    for prior in completed:
        if (
            prior.stage_id == stage.starting_lattice_from
            and prior.tuned_lattice is not None
        ):
            return prior.tuned_lattice
    return base_lattice


def _verification_step(run: Run) -> None:
    """Re-run the tuned lattice through the verifier backend and emit an event.

    Whether verification runs comes from plan_verification(run.config):
    dev/prod default ON, test default OFF, verify_override wins. Runs
    AFTER _emit_best_solution so any waiting cost sits behind the
    primary result the user already sees. Failures never break the run
    — they surface as summary.status="failed".
    """
    assert run.confirmed_requirements is not None
    if run.tuned_lattice is None or run.tuned_simulation is None:
        return

    plan = plan_verification(
        run.config,
        periodic=is_periodic_run(run.confirmed_requirements),
    )
    if not plan.should_run:
        return

    available, reason = get_backend(plan.verifier_backend).is_available()
    if not available:
        skipped = VerificationSummary(
            primary_backend=plan.primary_backend,
            verifier_backend=plan.verifier_backend,
            status="skipped",
            agreement="unknown",
            error=reason,
        )
        run.verification_summary = skipped
        _save_artifact(run, "verification.json", skipped.model_dump(mode="json"))
        return

    run.push("step", {"step": "step-verification", "status": "running"})
    summary = compute_verification(
        beam_for_pipeline(run.confirmed_requirements),
        run.tuned_lattice,
        run.tuned_simulation,
        plan,
    )
    run.verification_summary = summary
    _save_artifact(run, "verification.json", summary.model_dump(mode="json"))
    step_status = "done" if summary.status == "ok" else summary.status
    run.push("step", {"step": "step-verification", "status": step_status})


def _emit_best_solution(
    run: Run,
    result: OptimizationResult,
    *,
    lattice: LatticeDesign | None = None,
) -> None:
    """Re-simulate the tuned lattice from ``result.best_params`` and emit
    the best-solution SSE event.

    ``lattice`` names the base lattice apply_parameters writes into. The
    default (None) uses ``run.lattice_design`` — the single-stage legacy
    behavior. The multi-stage orchestrator passes the terminal stage's
    starting lattice here so best_params (which are indexed against that
    lattice's elements) land on the right magnets.
    """
    assert run.lattice_design is not None
    assert run.confirmed_requirements is not None
    base = lattice if lattice is not None else run.lattice_design
    run.push("step", {"step": "step-best", "status": "running"})
    tuned = apply_parameters(base, result.best_params)
    beam = beam_for_pipeline(run.confirmed_requirements)
    tuned = augment_lattice_units(beam, tuned)
    tuned_sim = simulate_design(
        beam, tuned, seed=run.seed, **_backend_kwargs_for_run(run)
    )
    run.tuned_lattice = tuned
    run.tuned_simulation = tuned_sim
    best_payload: dict = {
        "tuned_lattice": tuned.model_dump(mode="json"),
        "tuned_simulation": tuned_sim.model_dump(mode="json"),
        "initial_loss": result.initial_loss,
        "best_loss": result.best_loss,
        "best_params": result.best_params,
        "objective_names": list(result.objective_names),
        "initial_losses": (
            dict(result.initial_losses) if result.initial_losses else None
        ),
        "best_losses": dict(result.best_losses) if result.best_losses else None,
        "recommended_point_index": result.recommended_point_index,
        "pareto_front_size": len(result.pareto_front),
    }
    tuned_chrom = _maybe_compute_chromaticity_on(run, tuned)
    if tuned_chrom is not None:
        run.tuned_chromaticity = tuned_chrom
        best_payload["chromaticity"] = tuned_chrom.model_dump(mode="json")
    # Quality is computed here (rather than only in _finalize_run) so the
    # Best Solution card and Results pill render the honest signal before
    # the report-generation step finishes.
    quality_status, quality_reason = _evaluate_run_quality(run, None)
    best_payload["quality_status"] = quality_status
    best_payload["quality_reason"] = quality_reason
    # Hook for V3's autonomous loop: when BO didn't actually improve from the
    # planner seed, mark the run as a candidate for re-planning so the next
    # iteration can either try a topologically different design or widen the
    # search. best_payload.replan_recommended rides on the best_solution SSE
    # event; the indefinite-loop wrapper in V3 reads it from there.
    if quality_status == "partial":
        best_payload["replan_recommended"] = True
    _save_artifact(run, "best_solution.json", best_payload)
    run.push("section", {"id": "sec-best-solution"})
    run.push("best_solution", best_payload)
    status = "done" if tuned_sim.status == "ok" else "error"
    run.push("step", {"step": "step-best", "status": status})


def _maybe_compute_chromaticity_on(
    run: Run, lattice: LatticeDesign
) -> Chromaticity | None:
    assert run.confirmed_requirements is not None
    has_chrom_target = any(
        isinstance(o, ChromaticityMatch)
        for o in (
            run.typed_objectives
            or transform_objectives_regex(run.confirmed_requirements)
        )
    )
    has_sext = any(el.kind == "sextupole" for el in lattice.elements)
    if not has_chrom_target and not has_sext:
        return None
    try:
        return compute_chromaticity(run.confirmed_requirements, lattice, seed=run.seed)
    except Exception:
        return None


def _report_step(run: Run) -> None:
    if (
        run.confirmed_requirements is None
        or run.lattice_design is None
        or run.simulation_result is None
    ):
        run.push("step", {"step": "step-reporter", "status": "skipped"})
        return
    run.push("step", {"step": "step-reporter", "status": "running"})
    # Fast path: both lattice and beam were supplied as files, so the LLM
    # never framed the run — build a deterministic report from run state
    # instead of pretending to summarize prose we don't have. Periodic
    # runs are also fast-path-shaped from the report's standpoint — there
    # was no external beam to describe, and Elegant's matched=1 output is
    # what the report renders; skip the LLM narrator for those too.
    deterministic = run.lattice_file_path is not None and (
        run.beam_file_path is not None
        or is_periodic_run(run.confirmed_requirements)
    )
    if deterministic:
        try:
            output = build_deterministic_report(
                requirements=run.confirmed_requirements,
                lattice=run.lattice_design,
                simulation=run.simulation_result,
                optimization=run.optimization_result,
                tuned_simulation=run.tuned_simulation,
                lattice_file_path=run.lattice_file_path,
                beam_file_path=run.beam_file_path,
                chromaticity=run.tuned_chromaticity or run.chromaticity,
                stage_results=run.stage_results or None,
                stage_plan=run.stage_plan,
                typed_objectives=run.typed_objectives,
            )
        except Exception as exc:
            run.push("step", {"step": "step-reporter", "status": "error"})
            run.push("report_error", {"message": str(exc)})
            return
    else:
        run.push("thinking", {"active": True, "step": "step-reporter"})
        try:
            config = resolve_report_llm_config()
            output = generate_report(
                requirements=run.confirmed_requirements,
                lattice=run.lattice_design,
                simulation=run.simulation_result,
                optimization=run.optimization_result,
                tuned_simulation=run.tuned_simulation,
                config=config,
                sparse_verdict=run.sparse_verdict,
                chromaticity=run.tuned_chromaticity or run.chromaticity,
                stage_results=run.stage_results or None,
                stage_plan=run.stage_plan,
                typed_objectives=run.typed_objectives,
                objective_program=run.objective_program,
            )
        except Exception as exc:
            run.push("step", {"step": "step-reporter", "status": "error"})
            run.push("report_error", {"message": str(exc)})
            return
        finally:
            run.push("thinking", {"active": False, "step": "step-reporter"})
    run.report_name = output.name
    _save_artifact(run, "report.json", output.model_dump(mode="json"))
    _save_artifact(run, "report.md", output.report)
    run.push(
        "step",
        {"step": "step-reporter", "status": "done", "deterministic": deterministic},
    )
    run.push("section", {"id": "sec-results"})
    payload = output.model_dump(mode="json")
    if deterministic:
        payload["deterministic"] = True
    run.push("report", payload)


class _NoCacheStatic(StaticFiles):
    """Force revalidation so a cached app.js can't silently drop new SSE handlers."""

    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _asset_version() -> str:
    h = hashlib.sha256()
    for name in ("app.js", "style.css"):
        h.update((STATIC_DIR / name).read_bytes())
    return h.hexdigest()[:12]


@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
def index():
    """Serve index.html with hash-versioned ?v= on asset URLs."""
    html = (STATIC_DIR / "index.html").read_text()
    v = _asset_version()
    html = html.replace('"/app.js"', f'"/app.js?v={v}"').replace(
        '"/style.css"', f'"/style.css?v={v}"'
    )
    return HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})


app.mount("/", _NoCacheStatic(directory=STATIC_DIR, html=True), name="static")


def run_server(
    host: str = "localhost",
    port: int = 8080,
    runs_dir: Path = Path("runs"),
) -> None:
    global _runs_dir
    _runs_dir = runs_dir
    print(f"Agentic Accelerator Design  →  http://{host}:{port}")
    print(f"Run artifacts:              {runs_dir.resolve()}")
    print("Ctrl-C to stop.\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
