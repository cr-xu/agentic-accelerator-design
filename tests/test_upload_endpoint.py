"""Tests for /api/upload — multipart upload that persists a file and
returns the absolute path the frontend threads into /api/start."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.server import app


def test_upload_lattice_returns_path_under_runs_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)

    payload = b"D: DRIF, L=1.0\nQF: QUAD, L=0.2, K1=1.0\nUSER: LINE=(D, QF)\n"
    resp = client.post(
        "/api/upload?kind=lattice",
        files={"file": ("sample.lte", payload, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    path = Path(body["path"])
    assert path.exists()
    assert path.parent.parent == (tmp_path / "uploads").resolve()
    assert path.name == "sample.lte"
    assert path.read_bytes() == payload
    assert body["size"] == str(len(payload))


def test_upload_beam_accepts_arbitrary_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)

    payload = b"pickle bytes here"
    resp = client.post(
        "/api/upload?kind=beam",
        files={"file": ("beam.pkl", payload, "application/octet-stream")},
    )
    assert resp.status_code == 200
    path = Path(resp.json()["path"])
    assert path.exists()
    assert path.read_bytes() == payload


def test_upload_lattice_rejects_non_lte_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload?kind=lattice",
        files={"file": ("sample.txt", b"not a lattice", "text/plain")},
    )
    assert resp.status_code == 400
    assert ".lte" in resp.json()["detail"]


def test_upload_rejects_unknown_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload?kind=random",
        files={"file": ("x.bin", b"x", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "unknown kind" in resp.json()["detail"]


def test_upload_sanitizes_filename(tmp_path, monkeypatch):
    """Directory traversal via filename must not escape the uploads dir.
    The path component of a filename is stripped and any non-alnum/dot/
    dash/underscore characters are dropped."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload?kind=beam",
        files={"file": ("../../evil name.pkl", b"payload", "application/octet-stream")},
    )
    assert resp.status_code == 200
    path = Path(resp.json()["path"])
    # ../.. stripped by os.path.basename; space in "evil name" dropped by
    # the isalnum filter, leaving evilname.pkl. Critically the file lands
    # inside runs/uploads/<random>/, not the parent of tmp_path.
    assert path.parent.parent == (tmp_path / "uploads").resolve()
    assert "/" not in path.name
    assert path.name == "evilname.pkl"


def test_multi_line_upload_requires_dashboard_choice():
    response = TestClient(app).post(
        "/api/upload?kind=lattice",
        files={
            "file": ("branches.lte", b"D: DRIF\nFirst: LINE=(D)\nOther: LINE=(First,D)")
        },
    )
    assert response.json()["lines"] == ["First", "Other"]
    assert response.json()["default_line"] is None


def test_incomplete_profile_is_editable_before_tracking():
    response = TestClient(app).post(
        "/api/start",
        json={
            "prompt": "",
            "requirements": {
                "goal": "Focus beam",
                "incoming": {"kind": "gaussian_profile", "rms_radius_m": 0.001},
            },
        },
    )
    assert response.status_code == 400
    assert "horizontal RMS divergence" in response.json()["detail"]
