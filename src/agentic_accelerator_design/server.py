"""Web server for the Agentic Accelerator Design dashboard.

Start with:  aad serve --port 8080 --runs-dir runs/
"""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agentic Accelerator Design")

# API routes will be added here in later commits.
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
