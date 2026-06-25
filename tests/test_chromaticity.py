"""Regression tests for the chromaticity metric.

Several of these are gating tests: a future regression to linear-only
sextupole tracking (the original broken state) would fail
``test_sextupole_correction_changes_chromaticity`` instead of silently
showing ξ ≈ 0 forever.
"""

from __future__ import annotations

import math

import pytest

from agentic_accelerator_design.chromaticity import (
    DEFAULT_DELTA,
    compute_chromaticity,
)
from agentic_accelerator_design.models import (
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    Sextupole,
    TwissPlane,
)


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        energy_spread=0.0,  # CRN: pure energy offset, no spread on each track
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _reqs(
    topology: str = "transport", beam: BeamInput | None = None
) -> ParsedRequirements:
    return ParsedRequirements(
        summary="x",
        beam=beam or _beam(),
        notes=NotesBundle(),
        lattice_topology=topology,  # type: ignore[arg-type]
    )


def test_drift_only_lattice_has_negligible_chromaticity():
    """A pure-drift line has no chromatic effect to first order — CRN should
    make this read as essentially zero. If sample noise dominates here, the
    metric is useless for everything else."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=2.0)],
    )

    result = compute_chromaticity(_reqs(), lattice, seed=7)

    assert result.well_defined
    assert abs(result.xi_x) < 1e-3
    assert abs(result.xi_y) < 1e-3


def test_pure_fodo_has_finite_natural_chromaticity():
    """A FODO with no dispersion still has a tiny chromatic signal from
    the quad focusing scaling. The point is not the sign or magnitude but
    that the metric is well-defined and finite."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="fodo",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D3", length_m=0.5),
        ],
    )

    result = compute_chromaticity(_reqs("ring"), lattice, seed=7)

    assert result.well_defined
    assert result.mode == "ring"
    assert math.isfinite(result.xi_x)
    assert math.isfinite(result.xi_y)


def test_sextupole_correction_changes_chromaticity():
    """The gating test: a Sextupole in a dispersive region must measurably
    change the chromaticity metric vs the same lattice with k2=0. Under
    the previous tracking_method='linear' override (or any future regression
    that turns sextupoles into drifts) this would silently read identical."""
    pytest.importorskip("cheetah")

    def lattice(k2: float) -> LatticeDesign:
        return LatticeDesign(
            name="x",
            elements=[
                Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
                Drift(name="D1", length_m=0.5),
                Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
                Drift(name="D2", length_m=0.3),
                Sextupole(name="SF", length_m=0.2, k2_1_per_m3=k2),
                Drift(name="D3", length_m=0.3),
                Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
                Drift(name="D4", length_m=0.5),
            ],
        )

    reqs = _reqs("ring")
    c0 = compute_chromaticity(reqs, lattice(0.0), seed=7)
    c1 = compute_chromaticity(reqs, lattice(5000.0), seed=7)

    assert c0.well_defined and c1.well_defined
    # |Δξ| > 0.01 is ~10× the empirical noise floor (the drift-only test
    # shows |ξ| < 1e-3) and represents a real sextupole-driven chromatic
    # signal that the optimizer can drive. A regression that restores
    # linear-only sextupole tracking would silently report Δξ ≈ 0.
    delta_xi_x = abs(c1.xi_x - c0.xi_x)
    delta_xi_y = abs(c1.xi_y - c0.xi_y)
    assert max(delta_xi_x, delta_xi_y) > 0.01


def test_unstable_cell_returns_well_defined_false():
    """A wildly over-focused quad makes the perturbed-energy tracks
    diverge. The metric must report well_defined=False rather than
    silently emitting nan/inf to the loss path."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    result = compute_chromaticity(_reqs(), lattice, seed=7)

    assert not result.well_defined
    assert result.xi_x is None
    assert result.xi_y is None


def test_seed_determinism():
    """Same seed → identical chromaticity numbers, same as for simulate_design."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="dispersive",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=100.0),
            Drift(name="D3", length_m=0.3),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D4", length_m=0.5),
        ],
    )

    a = compute_chromaticity(_reqs(), lattice, seed=42)
    b = compute_chromaticity(_reqs(), lattice, seed=42)

    assert a.xi_x == b.xi_x
    assert a.xi_y == b.xi_y


def test_dispatch_records_mode_field():
    """The mode field flows through unchanged so the reporter / UI can
    label the metric correctly for the user."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift",
        elements=[Drift(name="D1", length_m=1.0)],
    )

    transport_result = compute_chromaticity(_reqs("transport"), lattice, seed=7)
    ring_result = compute_chromaticity(_reqs("ring"), lattice, seed=7)

    assert transport_result.mode == "transport"
    assert ring_result.mode == "ring"


def test_default_num_particles_auto_bumps_for_sextupole_lattices():
    """A sextupole present should silently raise num_particles to keep the
    chromatic signal above the second-moment noise floor."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="x",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=50.0),
            Drift(name="D2", length_m=0.3),
        ],
    )

    # Run the metric — we can't directly assert num_particles from outside,
    # but we can verify it doesn't raise and the result is well-defined.
    # The 5000-particle bump is exercised inside compute_chromaticity.
    result = compute_chromaticity(_reqs(), lattice, seed=7, delta=DEFAULT_DELTA)

    assert result.well_defined
    assert result.xi_x is not None
