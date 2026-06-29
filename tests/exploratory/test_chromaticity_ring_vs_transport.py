"""Mode-dispatch invariants for compute_chromaticity.

Today both ring and transport modes compute the same numerical slope; only the
mode field on the result object differs. These tests lock that contract in so a
future refactor that splits the formulas can't silently break either path.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agentic_accelerator_design.chromaticity import (
    DEFAULT_DELTA,
    SEXTUPOLE_NUM_PARTICLES,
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
from agentic_accelerator_design.simulation import DEFAULT_NUM_PARTICLES


def _beam(energy_eV: float = 1.0e9) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=energy_eV,
        energy_spread=0.0,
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


def _fodo_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="fodo",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D3", length_m=0.5),
        ],
    )


def _dispersive_sextupole_lattice(k2: float = 100.0) -> LatticeDesign:
    return LatticeDesign(
        name="dispersive",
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


def test_ring_and_transport_xi_x_are_bit_equal_on_fodo():
    """Same lattice, same seed → ring and transport must return identical xi_x."""
    pytest.importorskip("cheetah")
    lattice = _fodo_lattice()

    ring = compute_chromaticity(_reqs("ring"), lattice, seed=7)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=7)

    assert ring.well_defined and transport.well_defined
    assert ring.xi_x == transport.xi_x
    assert ring.mode == "ring"
    assert transport.mode == "transport"


def test_ring_and_transport_xi_y_are_bit_equal_on_fodo():
    """Same lattice, same seed → ring and transport must return identical xi_y."""
    pytest.importorskip("cheetah")
    lattice = _fodo_lattice()

    ring = compute_chromaticity(_reqs("ring"), lattice, seed=7)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=7)

    assert ring.well_defined and transport.well_defined
    assert ring.xi_y == transport.xi_y


def test_ring_and_transport_bit_equal_with_sextupoles_present():
    """Sextupole second-order map must respond identically across modes (same CRN)."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_lattice(k2=100.0)

    ring = compute_chromaticity(_reqs("ring"), lattice, seed=42)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=42)

    assert ring.well_defined and transport.well_defined
    assert ring.xi_x == transport.xi_x
    assert ring.xi_y == transport.xi_y


def test_mode_field_reflects_topology_for_all_three_cases():
    """Mode must echo lattice_topology for ring, transport, AND the 'unknown' default."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="drift", elements=[Drift(name="D1", length_m=1.0)]
    )

    ring = compute_chromaticity(_reqs("ring"), lattice, seed=7)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=7)
    # Default lattice_topology field is "unknown"; build via constructor without it.
    default_reqs = ParsedRequirements(
        summary="x", beam=_beam(), notes=NotesBundle()
    )
    default = compute_chromaticity(default_reqs, lattice, seed=7)

    assert ring.mode == "ring"
    assert transport.mode == "transport"
    # "unknown" must resolve to transport — never leak into the result.
    assert default.mode == "transport"


def test_unknown_topology_resolves_to_transport_mode():
    """Explicit 'unknown' (the placeholder for old artifacts) must resolve to transport."""
    pytest.importorskip("cheetah")
    lattice = _fodo_lattice()

    unknown = compute_chromaticity(_reqs("unknown"), lattice, seed=7)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=7)

    assert unknown.mode == "transport"
    # And the numerics must match transport (since unknown → transport).
    assert unknown.xi_x == transport.xi_x
    assert unknown.xi_y == transport.xi_y


def test_topology_does_not_affect_num_particles_auto_bump_for_sextupole():
    """Sextupole presence — not mode — governs the auto-bump to SEXTUPOLE_NUM_PARTICLES."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_lattice(k2=50.0)

    with patch(
        "agentic_accelerator_design.chromaticity.simulate_design",
        wraps=__import__(
            "agentic_accelerator_design.chromaticity", fromlist=["simulate_design"]
        ).simulate_design,
    ) as spy_ring:
        compute_chromaticity(_reqs("ring"), lattice, seed=7)
        ring_np_values = {
            call.kwargs["num_particles"] for call in spy_ring.call_args_list
        }

    with patch(
        "agentic_accelerator_design.chromaticity.simulate_design",
        wraps=__import__(
            "agentic_accelerator_design.chromaticity", fromlist=["simulate_design"]
        ).simulate_design,
    ) as spy_transport:
        compute_chromaticity(_reqs("transport"), lattice, seed=7)
        transport_np_values = {
            call.kwargs["num_particles"] for call in spy_transport.call_args_list
        }

    # Identical bump regardless of mode; both must hit SEXTUPOLE_NUM_PARTICLES.
    assert ring_np_values == {SEXTUPOLE_NUM_PARTICLES}
    assert transport_np_values == {SEXTUPOLE_NUM_PARTICLES}


def test_topology_does_not_affect_num_particles_for_non_sextupole_lattice():
    """No-sextupole lattices stay at DEFAULT_NUM_PARTICLES across both modes."""
    pytest.importorskip("cheetah")
    lattice = _fodo_lattice()

    with patch(
        "agentic_accelerator_design.chromaticity.simulate_design",
        wraps=__import__(
            "agentic_accelerator_design.chromaticity", fromlist=["simulate_design"]
        ).simulate_design,
    ) as spy_ring:
        compute_chromaticity(_reqs("ring"), lattice, seed=7)
        ring_np = {
            call.kwargs["num_particles"] for call in spy_ring.call_args_list
        }

    with patch(
        "agentic_accelerator_design.chromaticity.simulate_design",
        wraps=__import__(
            "agentic_accelerator_design.chromaticity", fromlist=["simulate_design"]
        ).simulate_design,
    ) as spy_transport:
        compute_chromaticity(_reqs("transport"), lattice, seed=7)
        transport_np = {
            call.kwargs["num_particles"] for call in spy_transport.call_args_list
        }

    assert ring_np == {DEFAULT_NUM_PARTICLES}
    assert transport_np == {DEFAULT_NUM_PARTICLES}


def test_well_defined_false_still_carries_mode_field_for_ring():
    """An unstable lattice must surface well_defined=False with ring mode preserved."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    result = compute_chromaticity(_reqs("ring"), lattice, seed=7)

    assert not result.well_defined
    assert result.xi_x is None
    assert result.xi_y is None
    # mode must still echo the requested topology even when values are None.
    assert result.mode == "ring"


def test_well_defined_false_still_carries_mode_field_for_transport():
    """An unstable lattice must surface well_defined=False with transport mode preserved."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="bad",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D", length_m=1.0),
        ],
    )

    result = compute_chromaticity(_reqs("transport"), lattice, seed=7)

    assert not result.well_defined
    assert result.xi_x is None
    assert result.xi_y is None
    assert result.mode == "transport"


def test_ring_and_transport_agree_on_well_defined_for_borderline_lattice():
    """Stability verdict must not depend on mode dispatch."""
    pytest.importorskip("cheetah")
    # Borderline: strong but not extreme focusing — sample stability flag.
    lattice = LatticeDesign(
        name="borderline",
        elements=[
            Quadrupole(name="QF", length_m=0.25, k1_1_per_m2=50.0),
            Drift(name="D1", length_m=0.4),
            Quadrupole(name="QD", length_m=0.25, k1_1_per_m2=-50.0),
            Drift(name="D2", length_m=0.4),
        ],
    )

    ring = compute_chromaticity(_reqs("ring"), lattice, seed=7)
    transport = compute_chromaticity(_reqs("transport"), lattice, seed=7)

    assert ring.well_defined == transport.well_defined
    # And when both are well-defined, xi values must also be bit-equal.
    if ring.well_defined:
        assert ring.xi_x == transport.xi_x
        assert ring.xi_y == transport.xi_y


def test_explicit_num_particles_overrides_for_both_modes_identically():
    """Passing num_particles explicitly disables the bump uniformly across modes."""
    pytest.importorskip("cheetah")
    lattice = _dispersive_sextupole_lattice(k2=100.0)

    ring = compute_chromaticity(
        _reqs("ring"), lattice, seed=42, num_particles=SEXTUPOLE_NUM_PARTICLES
    )
    transport = compute_chromaticity(
        _reqs("transport"),
        lattice,
        seed=42,
        num_particles=SEXTUPOLE_NUM_PARTICLES,
    )

    assert ring.well_defined and transport.well_defined
    assert ring.xi_x == transport.xi_x
    assert ring.xi_y == transport.xi_y


def test_delta_sweep_keeps_ring_and_transport_bit_equal():
    """At any delta, the two modes must still produce identical numerics."""
    pytest.importorskip("cheetah")
    lattice = _fodo_lattice()

    for delta in (DEFAULT_DELTA, 5.0e-4, 2.0e-3):
        ring = compute_chromaticity(_reqs("ring"), lattice, seed=7, delta=delta)
        transport = compute_chromaticity(
            _reqs("transport"), lattice, seed=7, delta=delta
        )
        assert ring.well_defined and transport.well_defined
        assert ring.xi_x == transport.xi_x, f"xi_x diverged at delta={delta}"
        assert ring.xi_y == transport.xi_y, f"xi_y diverged at delta={delta}"
