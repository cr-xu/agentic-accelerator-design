"""Web server for the Agentic Accelerator Design dashboard.

Start with:  aad serve --port 8080 --runs-dir runs/
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from .config import resolve_report_llm_config
from .models import LatticeDesign, ParsedRequirements
from .parser import parse_requirements
from .planner import design_lattice

_FRIENDLY_LABELS = {
    "summary": "Summary",
    "beam.particle": "Beam · Particle",
    "beam.energy_eV": "Beam · Energy",
    "beam.energy_spread": "Beam · σ_E / E",
    "beam.bunch_charge_C": "Beam · Bunch charge",
    "beam.bunch_length_m": "Beam · σ_z",
    "beam.emittance_x_normalized_m_rad": "Beam · ε_x norm",
    "beam.emittance_y_normalized_m_rad": "Beam · ε_y norm",
    "beam.twiss_x.beta_m": "Incoming Twiss · β_x",
    "beam.twiss_x.alpha": "Incoming Twiss · α_x",
    "beam.twiss_x.dispersion_m": "Incoming Twiss · η_x",
    "beam.twiss_x.dispersion_prime": "Incoming Twiss · η'_x",
    "beam.twiss_y.beta_m": "Incoming Twiss · β_y",
    "beam.twiss_y.alpha": "Incoming Twiss · α_y",
    "beam.twiss_y.dispersion_m": "Incoming Twiss · η_y",
    "beam.twiss_y.dispersion_prime": "Incoming Twiss · η'_y",
    "target.beta_x_m": "Target · β_x",
    "target.alpha_x": "Target · α_x",
    "target.beta_y_m": "Target · β_y",
    "target.alpha_y": "Target · α_y",
    "target.dispersion_x_m": "Target · η_x",
    "target.dispersion_y_m": "Target · η_y",
    "lattice.type": "Lattice · Type",
    "lattice.total_length_m": "Lattice · Length",
    "lattice.total_bend_angle_rad": "Lattice · Bend angle",
    "lattice.max_quad_strength_1_per_m2": "Lattice · Max |k1|",
    "lattice.needs_chromaticity_correction": "Lattice · Chromaticity correction",
    "lattice.needs_dispersion_suppression": "Lattice · Dispersion suppression",
    "lattice.needs_bunch_compression": "Lattice · Bunch compression",
    "lattice.periodic": "Lattice · Periodic cell",
    "objective": "Objective",
    "notes": "Notes",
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
app.state.runs = {}  # dict[run_id, Run]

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
        self.confirm_event = threading.Event()
        self.reject_event = threading.Event()
        self.parsed_requirements: ParsedRequirements | None = None
        self.confirmed_requirements: ParsedRequirements | None = None
        self.lattice_design: LatticeDesign | None = None

    def push(self, event: str, data: object | None = None) -> None:
        """Safe to call from any thread."""
        payload = {"event": event, "data": data or {}}
        self._loop.call_soon_threadsafe(self._deliver, payload)

    def close(self) -> None:
        """Safe to call from any thread."""
        self._loop.call_soon_threadsafe(self._close)

    def subscribe(self) -> asyncio.Queue[dict | None]:
        """Replays buffered history so late subscribers don't miss early events."""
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
    auto_approve: bool = False


class RunIdRequest(BaseModel):
    run_id: str


class ConfirmRequest(BaseModel):
    run_id: str
    requirements: dict | None = None  # edited form values; validated on receipt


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
                    yield ": keepalive\n\n"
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


@app.post("/api/start")
async def api_start(req: StartRequest):
    loop = asyncio.get_running_loop()
    run_id = uuid.uuid4().hex[:12]
    run = Run(run_id=run_id, loop=loop, prompt=req.prompt)
    app.state.runs[run_id] = run
    thread = threading.Thread(
        target=_run_pipeline,
        args=(run, req.auto_approve),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id}


@app.post("/api/stop")
async def api_stop(req: RunIdRequest):
    run = _get_run(req.run_id)
    run.stop_event.set()
    # Push restart + close directly so the UI responds even if the worker
    # is blocked in a sync LLM call.
    run.push("restart", {"prompt": run.prompt})
    run.close()
    return {"ok": True}


@app.post("/api/confirm")
async def api_confirm(req: ConfirmRequest):
    run = _get_run(req.run_id)
    if req.requirements is not None:
        try:
            run.confirmed_requirements = ParsedRequirements.model_validate(
                req.requirements
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=400, detail=_format_validation_error(exc)
            ) from exc
    run.confirm_event.set()
    return {"ok": True}


@app.post("/api/reject")
async def api_reject(req: RunIdRequest):
    _get_run(req.run_id).reject_event.set()
    return {"ok": True}


@app.get("/api/runs")
async def api_runs():
    if not _runs_dir.exists():
        return []
    summaries = []
    for run_dir in sorted(_runs_dir.iterdir(), reverse=True):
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
            }
        )
    return summaries


@app.get("/api/run/{run_id}")
async def api_run(run_id: str):
    run_dir = _runs_dir / run_id
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Run not found.")
    return json.loads(result_path.read_text())


def _run_pipeline(run: Run, auto_approve: bool) -> None:
    try:
        run.push("started", {"run_id": run.run_id, "prompt": run.prompt})
        _parse_step(run)
        if not _confirm_step(run, auto_approve):
            return
        _design_step(run)
        run.push("done", {"run_id": run.run_id})
    except Exception as exc:
        run.push("error_msg", {"message": str(exc)})
    finally:
        run.close()


def _parse_step(run: Run) -> None:
    run.push("step", {"step": "step-parser", "status": "running"})
    run.push("thinking", {"active": True})
    try:
        config = resolve_report_llm_config()
        requirements = parse_requirements(run.prompt, config)
    finally:
        run.push("thinking", {"active": False})
    run.parsed_requirements = requirements
    run.push("step", {"step": "step-parser", "status": "done"})
    run.push("section", {"id": "sec-requirements"})
    run.push("requirements", requirements.model_dump(mode="json"))


def _confirm_step(run: Run, auto_approve: bool, timeout: float = 600.0) -> bool:
    run.push("step", {"step": "step-confirm", "status": "running"})
    if auto_approve:
        run.confirmed_requirements = run.parsed_requirements
        run.push("step", {"step": "step-confirm", "status": "done"})
        return True
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if run.confirm_event.is_set():
            if run.confirmed_requirements is None:
                run.confirmed_requirements = run.parsed_requirements
            run.push("step", {"step": "step-confirm", "status": "done"})
            return True
        if run.reject_event.is_set():
            run.push("step", {"step": "step-confirm", "status": "error"})
            run.push("restart", {"prompt": run.prompt})
            return False
        if run.stop_event.is_set():
            run.push("step", {"step": "step-confirm", "status": "error"})
            run.push("error_msg", {"message": "Run stopped."})
            return False
        time.sleep(0.1)
    run.push("step", {"step": "step-confirm", "status": "error"})
    run.push("error_msg", {"message": "Confirmation timed out."})
    return False


def _design_step(run: Run) -> None:
    assert run.confirmed_requirements is not None
    run.push("step", {"step": "step-planner", "status": "running"})
    run.push("thinking", {"active": True})
    try:
        config = resolve_report_llm_config()
        design = design_lattice(run.confirmed_requirements, config)
    finally:
        run.push("thinking", {"active": False})
    run.lattice_design = design
    run.push("step", {"step": "step-planner", "status": "done"})
    run.push("section", {"id": "sec-lattice"})
    run.push("lattice", design.model_dump(mode="json"))


# Static files are mounted last so they don't shadow API routes.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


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
