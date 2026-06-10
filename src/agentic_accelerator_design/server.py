"""Web server for the Agentic Accelerator Design dashboard.

Start with:  aad serve --port 8080 --runs-dir runs/
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agentic Accelerator Design")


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


@app.get("/api/events")
async def api_events():
    return StreamingResponse(
        _pipeline.stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static files are mounted last so they don't shadow API routes.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


def run_server(
    host: str = "localhost",
    port: int = 8080,
    runs_dir: Path = Path("runs"),
) -> None:
    print(f"Agentic Accelerator Design  →  http://{host}:{port}")
    print(f"Run artifacts:              {runs_dir.resolve()}")
    print("Ctrl-C to stop.\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
