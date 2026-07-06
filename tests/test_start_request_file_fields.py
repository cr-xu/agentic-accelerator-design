"""Tests for the file-path fields on StartRequest and their validator."""

from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.server import StartRequest, _validate_ingest_paths, app


def test_start_request_defaults_file_paths_to_none():
    req = StartRequest(prompt="x")
    assert req.lattice_file_path is None
    assert req.beam_file_path is None


def test_start_request_accepts_string_paths():
    req = StartRequest(
        prompt="x",
        lattice_file_path="/tmp/lattice.lte",
        beam_file_path="/tmp/beam.junk",
    )
    assert req.lattice_file_path == "/tmp/lattice.lte"
    assert req.beam_file_path == "/tmp/beam.junk"


def test_validator_passes_when_both_paths_none():
    assert _validate_ingest_paths(None, None) == []


def test_validator_rejects_missing_lattice_file(tmp_path):
    errors = _validate_ingest_paths(str(tmp_path / "ghost.lte"), None)
    assert any("does not exist" in e for e in errors)


def test_validator_rejects_lattice_file_with_wrong_extension(tmp_path):
    bad = tmp_path / "lattice.txt"
    bad.write_text("D1: DRIF, L=1")
    errors = _validate_ingest_paths(str(bad), None)
    assert any("must end in .lte" in e for e in errors)


def test_validator_rejects_lattice_that_is_a_directory(tmp_path):
    errors = _validate_ingest_paths(str(tmp_path), None)
    assert any("is not a file" in e or "does not exist" in e for e in errors)


def test_validator_rejects_missing_beam_file(tmp_path):
    errors = _validate_ingest_paths(None, str(tmp_path / "ghost.pkl"))
    assert any("does not exist" in e for e in errors)


def test_validator_accepts_beam_file_with_any_extension(tmp_path):
    """Content sniffing handles arbitrary extensions; validator only cares
    that the path resolves to a real file."""
    weird = tmp_path / "beam.bizarre-extension"
    weird.write_bytes(b"some bytes; content check happens later")
    errors = _validate_ingest_paths(None, str(weird))
    assert errors == []


def test_validator_accepts_valid_lte_file(tmp_path):
    lte = tmp_path / "good.lte"
    lte.write_text("D: DRIF, L=1\nL: LINE=(D)\n")
    errors = _validate_ingest_paths(str(lte), None)
    assert errors == []


def test_validator_reports_multiple_errors_together(tmp_path):
    errors = _validate_ingest_paths(
        str(tmp_path / "ghost.lte"), str(tmp_path / "ghost.pkl")
    )
    assert len(errors) == 2


def test_api_start_returns_400_on_bad_paths(tmp_path, monkeypatch):
    """The HTTP layer must fail fast with a helpful message, not spawn a
    doomed pipeline thread."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)
    resp = client.post(
        "/api/start",
        json={
            "prompt": "test",
            "lattice_file_path": str(tmp_path / "missing.lte"),
        },
    )
    assert resp.status_code == 400
    assert "does not exist" in resp.json()["detail"]


def test_api_start_accepts_valid_paths_and_stores_on_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    lte = tmp_path / "ok.lte"
    lte.write_text("D: DRIF, L=1\nL: LINE=(D)\n")
    beam = tmp_path / "beam.dat"
    beam.write_bytes(b"placeholder contents; content check runs later")
    client = TestClient(app)
    resp = client.post(
        "/api/start",
        json={
            "prompt": "test",
            "lattice_file_path": str(lte),
            "beam_file_path": str(beam),
        },
    )
    assert resp.status_code == 200
    run_id = resp.json()["run_id"]
    run = app.state.runs[run_id]
    assert run.lattice_file_path == str(lte)
    assert run.beam_file_path == str(beam)
