"""F1b: GlobusComputeBackend — remote execution via a Globus Compute
endpoint.

Doesn't exercise a real endpoint (that's `scripts/globus_smoke_test.py`
against operator-supplied credentials). Focuses on:
  * Registration behavior — auto-registers when the SDK is importable.
  * is_available() reports SDK / endpoint config gaps cleanly.
  * submit() lazy-inits the Executor and forwards args verbatim.
  * Timeout + shutdown behavior.

Uses a stub Executor patched into `execution.globus` for the submit-
path tests so the tests run without opening a browser for Globus auth
and without hitting a real endpoint.
"""

from __future__ import annotations

import concurrent.futures

import pytest

from agentic_accelerator_design.execution import (
    get_execution_backend,
)
from agentic_accelerator_design.execution import globus as gc_module
from agentic_accelerator_design.execution import (
    register_backend,
    registered_execution_backend_names,
    unregister_backend,
)
from agentic_accelerator_design.execution.globus import (
    GlobusComputeBackend,
    _remote_simulate,
)
from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    TwissPlane,
)
from agentic_accelerator_design.simulation_backends.output import SimulationOutput


def _beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _drift_lattice() -> LatticeDesign:
    return LatticeDesign(name="d", elements=[Drift(name="d1", length_m=1.0)])


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_globus_backend_auto_registers_when_sdk_present():
    """The execution package's __init__ soft-imports the globus module.
    With globus-compute-sdk installed (as it is in this environment
    once F1b landed), the backend registers under name='globus'."""
    assert "globus" in registered_execution_backend_names()
    backend = get_execution_backend("globus")
    assert backend.name == "globus"
    assert isinstance(backend, GlobusComputeBackend)


# ---------------------------------------------------------------------------
# is_available()
# ---------------------------------------------------------------------------


def test_globus_is_available_reports_missing_endpoint_when_env_unset(monkeypatch):
    """Without AAD_GLOBUS_ENDPOINT_ID, the backend is not available —
    but the message must name the env var so an operator debugging
    config knows what to set."""
    monkeypatch.delenv("AAD_GLOBUS_ENDPOINT_ID", raising=False)
    backend = GlobusComputeBackend()
    ok, reason = backend.is_available()
    assert ok is False
    assert "AAD_GLOBUS_ENDPOINT_ID" in reason


def test_globus_is_available_true_when_endpoint_configured(monkeypatch):
    """With AAD_GLOBUS_ENDPOINT_ID set + SDK importable, is_available()
    reports the backend as ready. Doesn't ping the endpoint yet
    (deferred to a health-check follow-up per the module docstring)."""
    monkeypatch.setenv("AAD_GLOBUS_ENDPOINT_ID", "test-endpoint-uuid")
    backend = GlobusComputeBackend()
    ok, reason = backend.is_available()
    assert ok is True
    assert reason == ""


# ---------------------------------------------------------------------------
# submit() — Executor stubbed
# ---------------------------------------------------------------------------


def test_globus_submit_forwards_args_to_executor_and_returns_future_result(
    monkeypatch,
):
    """submit() lazy-inits an Executor, dispatches _remote_simulate
    with the full arg set, and returns the future's result. The stub
    Executor captures the args so we can assert the wire contract
    without a real endpoint."""
    monkeypatch.setenv("AAD_GLOBUS_ENDPOINT_ID", "stub-endpoint")
    captured: dict = {}

    class _StubExecutor:
        def __init__(self, endpoint_id):
            captured["endpoint_id"] = endpoint_id

        def submit(self, fn, *args, **kwargs):
            captured["fn"] = fn
            captured["args"] = args
            captured["kwargs"] = kwargs
            future: concurrent.futures.Future = concurrent.futures.Future()
            # Return whatever the LOCAL simulation would have produced;
            # proves the round-trip shape works even though we short-
            # circuit through the stub instead of a real endpoint.
            from agentic_accelerator_design.simulation_backends import get_backend

            result = get_backend(args[0]).simulate(
                args[1],
                args[2],
                seed=kwargs["seed"],
                num_particles=kwargs["num_particles"],
                matched=kwargs.get("matched", False),
            )
            future.set_result(result)
            return future

        def shutdown(self):
            captured["shutdown_called"] = True

    monkeypatch.setattr(gc_module, "Executor", _StubExecutor, raising=False)
    # Force the Executor lookup path to see the monkeypatched name —
    # the backend imports Executor inside submit(), so we swap it in
    # the module namespace globus.py imports FROM.
    import globus_compute_sdk

    monkeypatch.setattr(globus_compute_sdk, "Executor", _StubExecutor)

    backend = GlobusComputeBackend(endpoint_id="stub-endpoint")
    output = backend.submit(
        "cheetah",
        _beam(),
        _drift_lattice(),
        seed=7,
        num_particles=500,
    )

    assert captured["endpoint_id"] == "stub-endpoint"
    assert captured["fn"] is _remote_simulate
    assert captured["args"][0] == "cheetah"
    assert captured["args"][1].energy_eV == 1.0e9
    assert captured["args"][2].name == "d"
    assert captured["kwargs"]["seed"] == 7
    assert captured["kwargs"]["num_particles"] == 500
    assert captured["kwargs"]["matched"] is False
    assert isinstance(output, SimulationOutput)
    assert output.result.status == "ok"

    backend.shutdown()
    assert captured.get("shutdown_called") is True


def test_globus_submit_raises_when_backend_unavailable(monkeypatch):
    """A caller that dispatches to Globus without AAD_GLOBUS_ENDPOINT_ID
    set gets a clear RuntimeError — not an obscure KeyError from the
    lazy Executor init on a None endpoint."""
    monkeypatch.delenv("AAD_GLOBUS_ENDPOINT_ID", raising=False)
    backend = GlobusComputeBackend()
    with pytest.raises(RuntimeError, match="not available"):
        backend.submit(
            "cheetah",
            _beam(),
            _drift_lattice(),
            seed=0,
            num_particles=100,
        )


def test_globus_submit_reuses_executor_across_calls(monkeypatch):
    """Auth is expensive; the backend must construct an Executor once
    and reuse it. Verified by counting construct calls."""
    monkeypatch.setenv("AAD_GLOBUS_ENDPOINT_ID", "stub-endpoint")
    construct_count = 0

    class _StubExecutor:
        def __init__(self, endpoint_id):
            nonlocal construct_count
            construct_count += 1

        def submit(self, fn, *args, **kwargs):
            future: concurrent.futures.Future = concurrent.futures.Future()
            from agentic_accelerator_design.simulation_backends import get_backend

            future.set_result(
                get_backend(args[0]).simulate(
                    args[1],
                    args[2],
                    seed=kwargs["seed"],
                    num_particles=kwargs["num_particles"],
                )
            )
            return future

        def shutdown(self):
            pass

    import globus_compute_sdk

    monkeypatch.setattr(globus_compute_sdk, "Executor", _StubExecutor)

    backend = GlobusComputeBackend(endpoint_id="stub-endpoint")
    for _ in range(3):
        backend.submit("cheetah", _beam(), _drift_lattice(), seed=0, num_particles=100)
    assert construct_count == 1


def test_globus_submit_honors_task_timeout(monkeypatch):
    """A hung remote worker must not wedge the pipeline. submit()
    blocks on future.result(timeout=...) — verified by pointing the
    stub Executor at a never-completing future."""
    monkeypatch.setenv("AAD_GLOBUS_ENDPOINT_ID", "stub-endpoint")

    class _NeverCompleteExecutor:
        def __init__(self, endpoint_id):
            pass

        def submit(self, fn, *args, **kwargs):
            return concurrent.futures.Future()  # never completes

        def shutdown(self):
            pass

    import globus_compute_sdk

    monkeypatch.setattr(globus_compute_sdk, "Executor", _NeverCompleteExecutor)

    backend = GlobusComputeBackend(
        endpoint_id="stub-endpoint", task_timeout_seconds=0.1
    )
    with pytest.raises(concurrent.futures.TimeoutError):
        backend.submit("cheetah", _beam(), _drift_lattice(), seed=0, num_particles=100)


# ---------------------------------------------------------------------------
# _remote_simulate — the function shipped to the endpoint
# ---------------------------------------------------------------------------


def test_remote_simulate_delegates_to_registered_backend():
    """The shipped function is the entry point on the remote worker.
    Contract: given a backend name + args, return the same
    SimulationOutput the local backend would have. Tested locally
    since the function is just a delegate."""
    output = _remote_simulate(
        "cheetah",
        _beam(),
        _drift_lattice(),
        seed=1,
        num_particles=200,
    )
    assert isinstance(output, SimulationOutput)
    assert output.result.status == "ok"
    assert output.result.total_length_m == pytest.approx(1.0)


def test_remote_simulate_propagates_backend_errors():
    """Cheetah's NotImplementedError on matched=True is a load-bearing
    contract signal — it tells the routing layer to send ring runs to
    Elegant. That MUST survive the remote round-trip. Since the shipped
    function is a pure delegate, testing it locally covers the
    propagation case."""
    with pytest.raises(NotImplementedError, match="matched=True"):
        _remote_simulate(
            "cheetah",
            _beam(),
            _drift_lattice(),
            seed=0,
            num_particles=100,
            matched=True,
        )


# ---------------------------------------------------------------------------
# Config resolution — AAD_EXECUTION_BACKEND=globus wires through
# ---------------------------------------------------------------------------


def test_run_config_selects_globus_backend_when_env_var_matches(monkeypatch):
    """End-to-end config wiring: setting AAD_EXECUTION_BACKEND=globus
    lands 'globus' on RunConfig.execution_backend, and
    get_execution_backend picks up the registered instance."""
    from agentic_accelerator_design.run_config import load_run_config_from_env

    monkeypatch.setenv("AAD_EXECUTION_BACKEND", "globus")
    config = load_run_config_from_env()
    assert config.execution_backend == "globus"
    # Backend resolves without error even when AAD_GLOBUS_ENDPOINT_ID
    # is unset — is_available() reports the gap at check time rather
    # than the run-config layer.
    backend = get_execution_backend("globus")
    assert backend.name == "globus"
