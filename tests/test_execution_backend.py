"""F1a: ExecutionBackend Protocol + LocalExecutionBackend + config wiring.

Tests that the executor seam is complete: LocalExecutionBackend is
registered at package import, ``simulate_design_full`` delegates through
it, a stub executor can be plugged in without touching pipeline code,
and ``RunConfig.execution_backend`` resolves from ``AAD_EXECUTION_BACKEND``
with a safe fallback on unknown values.

See plan/ExecutionBackend.md for the two-axis simulator × executor taxonomy.
"""

from __future__ import annotations

import pytest

from agentic_accelerator_design.execution import (
    ExecutionBackend,
    get_execution_backend,
    register_backend,
    registered_execution_backend_names,
    unregister_backend,
)
from agentic_accelerator_design.execution.local import LocalExecutionBackend
from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    TwissPlane,
)
from agentic_accelerator_design.run_config import (
    DEFAULT_EXECUTION_BACKEND,
    EXECUTION_BACKEND_ENV_VAR,
    load_run_config_from_env,
)
from agentic_accelerator_design.simulation import simulate_design_full
from agentic_accelerator_design.simulation_backends import get_backend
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
# Registry
# ---------------------------------------------------------------------------


def test_local_execution_backend_registered_at_import():
    """Importing the execution package must register LocalExecutionBackend
    unconditionally — it's the safe default when no config is set."""
    assert "local" in registered_execution_backend_names()
    backend = get_execution_backend("local")
    assert backend.name == "local"
    assert isinstance(backend, LocalExecutionBackend)


def test_local_execution_backend_is_available_returns_true():
    """LocalExecutionBackend has no external dependency; is_available()
    always succeeds."""
    ok, reason = get_execution_backend("local").is_available()
    assert ok is True
    assert reason == ""


def test_get_execution_backend_raises_on_unknown_name():
    """Config typo — asking for a name that isn't registered — must
    surface as a clear KeyError with the registered set listed."""
    with pytest.raises(KeyError, match="No ExecutionBackend registered"):
        get_execution_backend("nope-not-registered")


def test_register_and_unregister_backend_isolates_stubs():
    """Tests can install a stub executor without contaminating other
    tests, and cleanup restores the registry."""

    class _Stub:
        name = "test-stub"

        def is_available(self):
            return True, ""

        def submit(self, backend_name, beam, lattice, **kw):
            raise AssertionError("should not be called by this test")

    register_backend(_Stub())
    try:
        assert "test-stub" in registered_execution_backend_names()
        assert get_execution_backend("test-stub").name == "test-stub"
    finally:
        unregister_backend("test-stub")
    assert "test-stub" not in registered_execution_backend_names()


# ---------------------------------------------------------------------------
# simulate_design_full delegates through the executor
# ---------------------------------------------------------------------------


def test_simulate_design_full_defaults_to_local_executor_when_none_passed():
    """The pipeline default: no executor arg → LocalExecutionBackend →
    inline simulate() call. Same behavior as before the seam existed."""
    pytest.importorskip("cheetah")
    output = simulate_design_full(_beam(), _drift_lattice())
    assert isinstance(output, SimulationOutput)
    assert output.result.status == "ok"
    assert output.result.total_length_m == pytest.approx(1.0)


def test_simulate_design_full_routes_through_supplied_executor():
    """A stub executor sees exactly the arguments simulate_design_full
    got, and its return value flows back to the caller. This is the
    contract a future GlobusExecutionBackend implements — no pipeline
    changes needed to plug it in."""
    pytest.importorskip("cheetah")
    captured: list = []

    class _CaptureExecutor:
        name = "capture"

        def is_available(self):
            return True, ""

        def submit(
            self, backend_name, beam, lattice, *, seed, num_particles, matched=False
        ):
            captured.append(
                {
                    "backend_name": backend_name,
                    "seed": seed,
                    "num_particles": num_particles,
                    "matched": matched,
                    "lattice_name": lattice.name,
                    "beam_energy": beam.energy_eV,
                }
            )
            # Delegate for real so downstream assertions have something
            # to look at — proves the executor can pass-through cleanly.
            return get_backend(backend_name).simulate(
                beam,
                lattice,
                seed=seed,
                num_particles=num_particles,
                matched=matched,
            )

    output = simulate_design_full(
        _beam(),
        _drift_lattice(),
        seed=7,
        num_particles=500,
        backend="cheetah",
        executor=_CaptureExecutor(),
    )
    assert output.result.status == "ok"
    assert len(captured) == 1
    call = captured[0]
    assert call["backend_name"] == "cheetah"
    assert call["seed"] == 7
    assert call["num_particles"] == 500
    assert call["matched"] is False
    assert call["lattice_name"] == "d"
    assert call["beam_energy"] == 1.0e9


def test_supplied_executor_can_short_circuit_without_touching_backend():
    """Extreme case: an executor returns a fabricated SimulationOutput
    without ever calling the underlying backend. Proves the executor
    layer really owns the dispatch — Cheetah / Elegant availability is
    orthogonal from the pipeline's standpoint. Useful for tests that
    want to drive downstream logic without a real simulation."""
    from agentic_accelerator_design.models import SimulationResult, TwissPoint

    stub_result = SimulationResult(
        status="ok",
        incoming=TwissPoint(
            s_m=0.0,
            beta_x_m=1.0,
            alpha_x=0.0,
            beta_y_m=1.0,
            alpha_y=0.0,
            sigma_x_m=0.0,
            sigma_y_m=0.0,
            energy_eV=1e9,
        ),
        outgoing=TwissPoint(
            s_m=1.0,
            beta_x_m=2.0,
            alpha_x=0.0,
            beta_y_m=2.0,
            alpha_y=0.0,
            sigma_x_m=0.0,
            sigma_y_m=0.0,
            energy_eV=1e9,
        ),
        per_element=[],
        total_length_m=1.0,
    )

    class _ShortCircuit:
        name = "short"

        def is_available(self):
            return True, ""

        def submit(self, *_a, **_kw):
            return SimulationOutput(result=stub_result)

    output = simulate_design_full(_beam(), _drift_lattice(), executor=_ShortCircuit())
    assert output.result is stub_result
    assert output.result.outgoing.beta_x_m == 2.0


# ---------------------------------------------------------------------------
# RunConfig wiring — AAD_EXECUTION_BACKEND env resolution
# ---------------------------------------------------------------------------


def test_run_config_defaults_execution_backend_to_local(monkeypatch):
    """No env var set → RunConfig.execution_backend == 'local'."""
    monkeypatch.delenv(EXECUTION_BACKEND_ENV_VAR, raising=False)
    config = load_run_config_from_env()
    assert config.execution_backend == DEFAULT_EXECUTION_BACKEND
    assert config.execution_backend == "local"


def test_run_config_accepts_env_var_for_registered_backend(monkeypatch):
    """When AAD_EXECUTION_BACKEND names a currently-registered backend,
    RunConfig picks it up. Uses a stub to avoid dependency on
    non-default backends being registered in this test environment."""

    class _StubExec:
        name = "stub-remote"

        def is_available(self):
            return True, ""

        def submit(self, *_a, **_kw):
            raise AssertionError("not called by this test")

    register_backend(_StubExec())
    try:
        monkeypatch.setenv(EXECUTION_BACKEND_ENV_VAR, "stub-remote")
        config = load_run_config_from_env()
        assert config.execution_backend == "stub-remote"
    finally:
        unregister_backend("stub-remote")


def test_run_config_falls_back_to_local_on_unknown_backend(monkeypatch, caplog):
    """A typo / stale config value must NOT crash the run — the resolver
    logs a warning and falls back to 'local' so the pipeline stays
    operational."""
    monkeypatch.setenv(EXECUTION_BACKEND_ENV_VAR, "typo-executor")
    with caplog.at_level("WARNING"):
        config = load_run_config_from_env()
    assert config.execution_backend == "local"
    # Warning names both the offending value and the fallback so an
    # operator debugging config sees the whole story in one message.
    assert any(
        "typo-executor" in record.message and "local" in record.message
        for record in caplog.records
    )


def test_run_config_ignores_empty_env_var(monkeypatch):
    """Empty AAD_EXECUTION_BACKEND (as opposed to unset) should behave
    the same as unset — fall back to the default, don't warn about
    an empty string as if it were a typo."""
    monkeypatch.setenv(EXECUTION_BACKEND_ENV_VAR, "   ")
    config = load_run_config_from_env()
    assert config.execution_backend == "local"
