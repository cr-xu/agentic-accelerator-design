"""Keep simulated runs and generated objective examples local to each test."""

import pytest

from agentic_accelerator_design import server


@pytest.fixture(autouse=True)
def isolated_run_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(server.app.state, "runs", {})
    monkeypatch.setattr(server, "_runs_dir", tmp_path / "runs")
    monkeypatch.setenv("AAD_OBJECTIVE_MEMORY_DIR", str(tmp_path / "objective-memory"))
