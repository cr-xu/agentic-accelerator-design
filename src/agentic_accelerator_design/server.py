"""Web server for the Agentic Accelerator Design dashboard.

Start with:  aad serve --port 8080 --runs-dir runs/
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agentic Accelerator Design")

_runs_dir: Path = Path("runs")


class PipelineState:
    def __init__(self) -> None:
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._stop = threading.Event()
        self._confirm = threading.Event()
        self.run_id: str | None = None

    def push(self, event: str, data: object = None) -> None:
        self._queue.put({"event": event, "data": data or {}})

    def stop(self) -> None:
        self._stop.set()

    def confirm(self) -> None:
        self._confirm.set()

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    def wait_for_confirm(self, timeout: float = 300.0) -> bool:
        return self._confirm.wait(timeout)

    def reset(self) -> None:
        self._stop.clear()
        self._confirm.clear()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    async def stream(self):
        loop = asyncio.get_event_loop()
        while True:
            try:
                item = await loop.run_in_executor(
                    None, lambda: self._queue.get(timeout=15)
                )
                if item is None:
                    return
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"
            except queue.Empty:
                yield ": keepalive\n\n"


_pipeline = PipelineState()


class StartRequest(BaseModel):
    prompt: str
    auto_approve: bool = False


@app.get("/api/events")
async def api_events():
    return StreamingResponse(
        _pipeline.stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/start")
async def api_start(req: StartRequest):
    if _pipeline.run_id is not None:
        raise HTTPException(status_code=409, detail="A run is already in progress.")
    run_id = uuid.uuid4().hex[:12]
    _pipeline.reset()
    _pipeline.run_id = run_id
    thread = threading.Thread(
        target=_run_pipeline,
        args=(run_id, req.prompt, req.auto_approve),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id}


@app.post("/api/stop")
async def api_stop():
    _pipeline.stop()
    return {"ok": True}


@app.post("/api/confirm")
async def api_confirm():
    _pipeline.confirm()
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
        summaries.append({
            "id": run_dir.name,
            "name": data.get("name", run_dir.name),
            "status": data.get("status", "unknown"),
            "best_loss": data.get("best_loss"),
            "date": data.get("date"),
        })
    return summaries


@app.get("/api/run/{run_id}")
async def api_run(run_id: str):
    run_dir = _runs_dir / run_id
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Run not found.")
    return json.loads(result_path.read_text())


def _run_pipeline(run_id: str, prompt: str, auto_approve: bool) -> None:
    _pipeline.push("started", {"run_id": run_id, "prompt": prompt})
    _pipeline.push("done", {"run_id": run_id})
    _pipeline.run_id = None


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
