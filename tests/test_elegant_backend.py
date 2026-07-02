"""End-to-end ElegantBackend tests. Skipped when elegant / soliday.sdds absent."""

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    Marker,
    Monitor,
    Quadrupole,
    Sextupole,
    TwissPlane,
)
from agentic_accelerator_design.simulation import simulate_design
from agentic_accelerator_design.simulation_backends import get_backend

_backend = get_backend("elegant")
_available, _reason = _backend.is_available()
if not _available:
    pytest.skip(f"ElegantBackend not available: {_reason}", allow_module_level=True)


def _electron_beam(beta: float = 5.0) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=beta),
        twiss_y=TwissPlane(beta_m=beta),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def test_elegant_backend_registered_and_reports_ok():
    assert _backend.name == "elegant"
    ok, reason = _backend.is_available()
    assert ok, reason


def test_elegant_supported_kinds_covers_drift_quad_dipole_marker_monitor():
    kinds = _backend.supported_kinds()
    for expected in ("drift", "quadrupole", "sextupole", "dipole", "monitor", "marker"):
        assert expected in kinds


def test_elegant_simulates_pure_drift_and_returns_ok_result():
    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="pure-drift",
        description="single 2 m drift",
        elements=[Drift(name="d1", length_m=2.0)],
    )
    result = simulate_design(beam, lattice, backend="elegant")
    assert result.status == "ok"
    # initial + after-drift = 2 points
    assert len(result.per_element) == 2
    assert result.per_element[0].beta_x_m == pytest.approx(5.0, rel=1e-6)
    # β(s) = β0 + s^2/β0 for α=0 initial; here 5 + 4/5 = 5.8
    assert result.outgoing.beta_x_m == pytest.approx(5.8, rel=1e-6)
    assert result.outgoing.s_m == pytest.approx(2.0)


def test_elegant_quad_drift_quad_produces_focussed_output():
    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="qdq",
        description="focus-drift-defocus",
        elements=[
            Quadrupole(name="qf", length_m=0.2, k1_1_per_m2=1.5),
            Drift(name="d", length_m=1.0),
            Quadrupole(name="qd", length_m=0.2, k1_1_per_m2=-1.5),
        ],
    )
    result = simulate_design(beam, lattice, backend="elegant")
    assert result.status == "ok"
    assert len(result.per_element) == 4
    assert result.outgoing.beta_x_m > 0.0 and result.outgoing.beta_y_m > 0.0


def test_elegant_lattice_ordering_matches_cheetah_per_element_count():
    beam = _electron_beam()
    lattice = LatticeDesign(
        name="mixed",
        description="one of each supported kind",
        elements=[
            Drift(name="d", length_m=0.5),
            Quadrupole(name="q", length_m=0.2, k1_1_per_m2=1.0),
            Sextupole(name="s", length_m=0.1, k2_1_per_m3=5.0),
            Monitor(name="bpm", length_m=0.0),
            Marker(name="end", length_m=0.0),
        ],
    )
    r_el = simulate_design(beam, lattice, backend="elegant")
    r_ch = simulate_design(beam, lattice, backend="cheetah")
    assert r_el.status == "ok"
    assert r_ch.status == "ok"
    assert len(r_el.per_element) == len(r_ch.per_element)


def test_elegant_bad_lattice_returns_failed_status_not_crash():
    # Elegant rejects zero-length CSBEND with nonzero angle; use it as a
    # deterministic failure trigger to prove the backend surfaces failures
    # via SimulationResult instead of raising.
    from agentic_accelerator_design.models import Dipole

    beam = _electron_beam()
    lattice = LatticeDesign(
        name="bad-dipole",
        description="degenerate dipole",
        elements=[Dipole(name="b", length_m=0.0, bend_angle_rad=0.1)],
    )
    result = simulate_design(beam, lattice, backend="elegant")
    assert result.status == "failed"
    assert result.error is not None
    assert len(result.error) > 0
