"""Web server for the Agentic Accelerator Design dashboard.

Start with:  aad serve --port 8080 --runs-dir runs/
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agentic Accelerator Design")
app.state.runs = {}  # dict[run_id, Run]

_runs_dir: Path = Path("runs")


class Run:
    """State for a single pipeline run with SSE fan-out to many subscribers."""

    def __init__(self, run_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self.run_id = run_id
        self._loop = loop
        self._subscribers: list[asyncio.Queue[dict | None]] = []
        self._history: list[dict] = []
        self._done = False
        self.stop_event = threading.Event()
        self.confirm_event = threading.Event()
        self.reject_event = threading.Event()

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
    run = Run(run_id=run_id, loop=loop)
    app.state.runs[run_id] = run
    thread = threading.Thread(
        target=_run_pipeline,
        args=(run, req.prompt, req.auto_approve),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id}


@app.post("/api/stop")
async def api_stop(req: RunIdRequest):
    _get_run(req.run_id).stop_event.set()
    return {"ok": True}


@app.post("/api/confirm")
async def api_confirm(req: RunIdRequest):
    _get_run(req.run_id).confirm_event.set()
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


def _run_pipeline(run: Run, prompt: str, auto_approve: bool) -> None:
    run.push("started", {"run_id": run.run_id, "prompt": prompt})
    run.push("done", {"run_id": run.run_id})
    run.close()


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
