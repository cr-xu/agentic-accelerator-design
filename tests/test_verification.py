"""Unit tests for verification.compute_verification.

Uses stub backends for the "controlled disagreement" and "raise inside
simulate()" paths so tests don't depend on the elegant binary being
installed. One test does use the real elegant backend to cover the
happy path; that one is skipped when Elegant isn't available.
"""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    Quadrupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
    VerificationPlan,
)
from agentic_accelerator_design.run_config import RunConfig
from agentic_accelerator_design.simulation import simulate_design
from agentic_accelerator_design.simulation_backends import (
    get_backend,
    register_backend,
    unregister_backend,
)
from agentic_accelerator_design.verification import (
    compute_verification,
    plan_verification,
)


def _plan(verifier_name: str = "elegant") -> VerificationPlan:
    """Build a default 'run it' plan with the named verifier."""
    return VerificationPlan(
        should_run=True,
        primary_backend="cheetah",
        verifier_backend=verifier_name,
    )


def _electron_beam(beta: float = 5.0) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=beta),
        twiss_y=TwissPlane(beta_m=beta),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _simple_drift_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="d", description="d", elements=[Drift(name="d", length_m=1.0)]
    )


def _make_twiss_point(
    *, beta_x: float, beta_y: float, alpha_x: float = 0.0, alpha_y: float = 0.0
) -> TwissPoint:
    return TwissPoint(
        s_m=1.0,
        beta_x_m=beta_x,
        alpha_x=alpha_x,
        beta_y_m=beta_y,
        alpha_y=alpha_y,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
        dispersion_x_m=0.0,
        dispersion_y_m=0.0,
    )


class _StubBackend:
    """Backend whose simulate() returns a caller-supplied SimulationResult.

    Used to inject controlled outputs (or exceptions) so we can exercise
    every branch of compute_verification without relying on elegant.
    """

    def __init__(self, name: str, response=None, raises: Exception | None = None):
        self.name = name
        self._response = response
        self._raises = raises

    def is_available(self):
        return True, ""

    def supported_kinds(self):
        return {"drift", "quadrupole"}

    def simulate(self, beam, lattice, *, seed, num_particles, matched=False):
        if self._raises is not None:
            raise self._raises
        # Backend contract post-M1: return a SimulationOutput wrapping the
        # flat SimulationResult; simulate_design unwraps at the boundary.
        # ``matched`` is part of the post-B2 backend contract; stub ignores
        # it because these verification tests only exercise transport mode.
        from agentic_accelerator_design.simulation_backends.output import (
            SimulationOutput,
        )

        return SimulationOutput(result=self._response)


@pytest.fixture
def register_stub():
    """Register a stub backend and clean it up when the test ends."""
    registered: list[str] = []

    def _register(stub: _StubBackend) -> None:
        register_backend(stub)
        registered.append(stub.name)

    yield _register

    for name in registered:
        unregister_backend(name)


def test_compute_verification_returns_good_when_backends_agree():
    """Two stubs returning identical results → agreement='good'."""
    beam = _electron_beam()
    lattice = _simple_drift_lattice()

    identical = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.2, beta_y=5.2),
        per_element=[
            _make_twiss_point(beta_x=5.0, beta_y=5.0),
            _make_twiss_point(beta_x=5.2, beta_y=5.2),
        ],
        total_length_m=1.0,
    )
    stub = _StubBackend("stub-good", response=identical)
    register_backend(stub)
    try:
        summary = compute_verification(beam, lattice, identical, _plan("stub-good"))
    finally:
        unregister_backend("stub-good")

    assert summary.status == "ok"
    assert summary.agreement == "good"
    assert summary.outgoing_beta_x_rel_diff == pytest.approx(0.0)
    assert summary.outgoing_beta_y_rel_diff == pytest.approx(0.0)
    assert summary.error is None


def test_compute_verification_returns_questionable_when_beta_diff_exceeds_5pct(
    register_stub,
):
    """β differs by 10% → past 5% good threshold, still under 25% poor threshold."""
    beam = _electron_beam()
    lattice = _simple_drift_lattice()

    primary = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    verifier_response = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.5, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.5, beta_y=5.0)],
        total_length_m=1.0,
    )
    register_stub(_StubBackend("stub-10pct", response=verifier_response))

    summary = compute_verification(beam, lattice, primary, _plan("stub-10pct"))
    assert summary.status == "ok"
    assert summary.agreement == "questionable"
    assert summary.outgoing_beta_x_rel_diff == pytest.approx(0.1, rel=1e-6)
    assert summary.outgoing_beta_y_rel_diff == pytest.approx(0.0)


def test_compute_verification_returns_poor_when_beta_diff_exceeds_25pct(register_stub):
    beam = _electron_beam()
    lattice = _simple_drift_lattice()

    primary = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    verifier_response = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=7.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=7.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    register_stub(_StubBackend("stub-40pct", response=verifier_response))

    summary = compute_verification(beam, lattice, primary, _plan("stub-40pct"))
    assert summary.agreement == "poor"


def test_compute_verification_returns_failed_when_verifier_raises(register_stub):
    beam = _electron_beam()
    lattice = _simple_drift_lattice()
    primary = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    register_stub(_StubBackend("stub-boom", raises=RuntimeError("verifier exploded")))
    summary = compute_verification(beam, lattice, primary, _plan("stub-boom"))
    assert summary.status == "failed"
    assert summary.agreement == "unknown"
    assert summary.error is not None
    assert "verifier exploded" in summary.error


def test_compute_verification_returns_failed_when_verifier_returns_failed_status(
    register_stub,
):
    beam = _electron_beam()
    lattice = _simple_drift_lattice()
    primary = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    failed = SimulationResult(
        status="failed",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=0.0,
        error="synthetic verifier failure",
    )
    register_stub(_StubBackend("stub-failed", response=failed))
    summary = compute_verification(beam, lattice, primary, _plan("stub-failed"))
    assert summary.status == "failed"
    assert summary.agreement == "unknown"
    assert summary.error == "synthetic verifier failure"
    assert summary.verifier_result is failed  # preserved for debugging


def test_compute_verification_returns_questionable_when_fallback_warnings_present(
    register_stub,
):
    """A warning-carrying but numerically-close result must not badge as 'good'."""
    beam = _electron_beam()
    lattice = _simple_drift_lattice()
    primary = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
    )
    verifier_response = SimulationResult(
        status="ok",
        incoming=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        outgoing=_make_twiss_point(beta_x=5.0, beta_y=5.0),
        per_element=[_make_twiss_point(beta_x=5.0, beta_y=5.0)],
        total_length_m=1.0,
        warnings=["element kind 'cavity' fell back to DRIF"],
    )
    register_stub(_StubBackend("stub-warn", response=verifier_response))
    summary = compute_verification(beam, lattice, primary, _plan("stub-warn"))
    assert summary.status == "ok"
    assert summary.agreement == "questionable"
    assert summary.warnings == ["element kind 'cavity' fell back to DRIF"]


def test_plan_verification_reflects_run_mode_and_override():
    """plan_verification wires RunConfig into a plan the verifier step consumes."""
    dev_plan = plan_verification(RunConfig(mode="dev"))
    assert dev_plan.should_run is True
    assert dev_plan.primary_backend == "cheetah"
    assert dev_plan.verifier_backend == "elegant"
    assert "dev" in dev_plan.reason

    test_plan = plan_verification(RunConfig(mode="test"))
    assert test_plan.should_run is False
    assert "test" in test_plan.reason

    forced_on = plan_verification(RunConfig(mode="test", verify_override=True))
    assert forced_on.should_run is True
    assert "override" in forced_on.reason.lower()


@pytest.mark.skipif(
    not get_backend("elegant").is_available()[0],
    reason="elegant / soliday.sdds not available in this env",
)
def test_compute_verification_real_elegant_agrees_with_cheetah_on_simple_lattice():
    """End-to-end happy path: real Cheetah + real Elegant on a simple lattice."""
    beam = _electron_beam()
    lattice = LatticeDesign(
        name="qd",
        description="quad-drift",
        elements=[
            Quadrupole(name="q", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="d", length_m=1.0),
        ],
    )
    primary = simulate_design(beam, lattice, backend="cheetah")
    assert primary.status == "ok"
    summary = compute_verification(beam, lattice, primary, _plan("elegant"))
    assert summary.status == "ok"
    assert summary.agreement == "good"
    assert summary.outgoing_beta_x_rel_diff is not None
    assert math.isfinite(summary.outgoing_beta_x_rel_diff)
    assert summary.outgoing_beta_x_rel_diff < 0.05
