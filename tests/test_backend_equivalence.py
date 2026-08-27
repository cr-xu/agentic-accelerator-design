"""Cross-backend physics equivalence: Cheetah vs Elegant on simple lattices.

If both backends implement linear optics correctly, per-element β and α
must agree within numerical tolerance on lattices that only exercise
linear elements (drift, quadrupole, dipole). Sample-noise from Cheetah's
particle beam (default 2000 particles) sets the practical floor; on the
simple lattices below the agreement is typically 6+ significant figures.

Skipped as a whole module when either backend cannot run in this env.
"""

import math

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    Quadrupole,
    TwissPlane,
)
from agentic_accelerator_design.simulation import simulate_design
from agentic_accelerator_design.simulation_backends import get_backend

_cheetah_ok, _cheetah_reason = get_backend("cheetah").is_available()
_elegant_ok, _elegant_reason = get_backend("elegant").is_available()
if not _cheetah_ok:
    pytest.skip(f"Cheetah unavailable: {_cheetah_reason}", allow_module_level=True)
if not _elegant_ok:
    pytest.skip(f"Elegant unavailable: {_elegant_reason}", allow_module_level=True)


def _electron_beam(beta: float = 5.0) -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=beta),
        twiss_y=TwissPlane(beta_m=beta),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def _run_both(beam, lattice):
    return (
        simulate_design(beam, lattice, backend="cheetah"),
        simulate_design(beam, lattice, backend="elegant"),
    )


def test_pure_drift_matches_analytical_and_backends_agree():
    """β(s) = β₀ + s²/β₀ for α₀=0; both backends must hit that identity."""
    beam = _electron_beam(beta=5.0)
    drift_length = 5.0
    lattice = LatticeDesign(
        name="d",
        description="pure drift",
        elements=[Drift(name="d", length_m=drift_length)],
    )
    r_ch, r_el = _run_both(beam, lattice)
    assert r_ch.status == "ok" and r_el.status == "ok"

    expected_beta = 5.0 + drift_length**2 / 5.0  # 10.0
    # Both backends must match analytical to ~machine precision.
    assert r_ch.outgoing.beta_x_m == pytest.approx(expected_beta, rel=1e-4)
    assert r_el.outgoing.beta_x_m == pytest.approx(expected_beta, rel=1e-9)
    # And each other tight — Elegant is analytical, Cheetah is
    # sampled but the drift makes sample-noise negligible.
    assert r_ch.outgoing.beta_x_m == pytest.approx(r_el.outgoing.beta_x_m, rel=1e-4)


def test_quad_drift_quad_backends_agree_on_outgoing_twiss():
    """Focus-drift-defocus in x: both backends should track linear optics identically."""
    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="qdq",
        description="quad-drift-quad",
        elements=[
            Quadrupole(name="qf", length_m=0.2, k1_1_per_m2=1.5),
            Drift(name="d", length_m=1.0),
            Quadrupole(name="qd", length_m=0.2, k1_1_per_m2=-1.5),
        ],
    )
    r_ch, r_el = _run_both(beam, lattice)
    assert r_ch.status == "ok" and r_el.status == "ok"

    assert r_ch.outgoing.beta_x_m == pytest.approx(r_el.outgoing.beta_x_m, rel=0.02)
    assert r_ch.outgoing.beta_y_m == pytest.approx(r_el.outgoing.beta_y_m, rel=0.02)
    assert r_ch.outgoing.alpha_x == pytest.approx(r_el.outgoing.alpha_x, abs=0.05)
    assert r_ch.outgoing.alpha_y == pytest.approx(r_el.outgoing.alpha_y, abs=0.05)


def test_fodo_cell_backends_agree_per_element():
    """FODO cell — canonical building block. Every element's β/α must match."""
    beam = _electron_beam(beta=5.0)
    k = 0.5
    l_quad = 0.5
    l_drift = 2.0
    lattice = LatticeDesign(
        name="fodo",
        description="focus - drift - defocus - drift",
        elements=[
            Quadrupole(name="qf", length_m=l_quad, k1_1_per_m2=k),
            Drift(name="d1", length_m=l_drift),
            Quadrupole(name="qd", length_m=l_quad, k1_1_per_m2=-k),
            Drift(name="d2", length_m=l_drift),
        ],
    )
    r_ch, r_el = _run_both(beam, lattice)
    assert r_ch.status == "ok" and r_el.status == "ok"
    assert len(r_ch.per_element) == len(r_el.per_element)

    for i, (p_ch, p_el) in enumerate(zip(r_ch.per_element, r_el.per_element)):
        # Both s-coordinates share the same lattice geometry.
        assert p_ch.s_m == pytest.approx(p_el.s_m, abs=1e-9), f"s mismatch at {i}"
        assert p_ch.beta_x_m == pytest.approx(
            p_el.beta_x_m, rel=0.03
        ), f"beta_x at index {i}: {p_ch.beta_x_m} vs {p_el.beta_x_m}"
        assert p_ch.beta_y_m == pytest.approx(p_el.beta_y_m, rel=0.03)
        assert p_ch.alpha_x == pytest.approx(p_el.alpha_x, abs=0.05)
        assert p_ch.alpha_y == pytest.approx(p_el.alpha_y, abs=0.05)


def test_dipole_bend_backends_agree_on_outgoing_twiss():
    """Non-zero bend angle exercises the CSBEND/Cheetah Dipole path in both."""
    beam = _electron_beam(beta=10.0)
    lattice = LatticeDesign(
        name="dipole-only",
        description="single small-angle bend",
        elements=[
            Drift(name="d1", length_m=1.0),
            Dipole(name="b", length_m=1.0, bend_angle_rad=math.radians(2.0)),
            Drift(name="d2", length_m=1.0),
        ],
    )
    r_ch, r_el = _run_both(beam, lattice)
    assert r_ch.status == "ok" and r_el.status == "ok"

    # Rectangular-bend (no edge angles) β agreement — same tolerance as
    # the FODO test; dipole tracking is linear at first order.
    assert r_ch.outgoing.beta_x_m == pytest.approx(r_el.outgoing.beta_x_m, rel=0.03)
    assert r_ch.outgoing.beta_y_m == pytest.approx(r_el.outgoing.beta_y_m, rel=0.03)


def test_backends_agree_on_total_length_for_mixed_lattice():
    """Every backend must report the same integrated s at the exit."""
    beam = _electron_beam()
    lattice = LatticeDesign(
        name="lengths",
        description="assorted-length pieces",
        elements=[
            Drift(name="d1", length_m=0.5),
            Quadrupole(name="q", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="d2", length_m=1.3),
            Dipole(name="b", length_m=0.75, bend_angle_rad=0.01),
            Drift(name="d3", length_m=0.4),
        ],
    )
    r_ch, r_el = _run_both(beam, lattice)
    assert r_ch.status == "ok" and r_el.status == "ok"
    assert r_ch.total_length_m == pytest.approx(r_el.total_length_m, abs=1e-9)
    assert r_ch.outgoing.s_m == pytest.approx(r_el.outgoing.s_m, abs=1e-9)


def test_backends_agree_on_r16_after_dipole_and_drift():
    """R_16 (x ← δp/p coupling — physically the dispersion generated by a
    dipole and propagated through the downstream drift) must agree between
    Cheetah's ``Segment.first_order_transfer_map`` and Elegant's parsed
    ``matrix_R_cumulative`` at the exit, AND both must match the closed
    form for a sector bend:

        R_16 = ρ (1 − cos θ) + d sin θ

    Cheetah's convention is a 7×7 augmented matrix with the physical 6×6
    in the top-left; R[0,5] is the same physical quantity Elegant labels
    R_16. If either backend's linear-optics dispersion is off, this three-
    way check pins down which."""
    import math

    import cheetah as _cheetah
    import torch as _torch  # local import so module-level skip still guards

    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import (
        ElegantOutput,
    )

    theta = 0.01
    l_bend = 1.0
    l_drift = 1.0
    rho = l_bend / theta
    expected_r16 = rho * (1.0 - math.cos(theta)) + l_drift * math.sin(theta)

    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="drift-bend-drift",
        description="cross-backend R_16 comparison geometry",
        elements=[
            Drift(name="d0", length_m=0.5),
            Dipole(name="b", length_m=l_bend, bend_angle_rad=theta),
            Drift(name="d1", length_m=l_drift),
        ],
    )

    # Cheetah side: build the same geometry directly and read R[0,5] off
    # its analytic first-order transfer map (no particle tracking noise
    # in this path).
    seg = _cheetah.Segment(
        [
            _cheetah.Drift(length=_torch.tensor(0.5), name="d0"),
            _cheetah.Dipole(
                length=_torch.tensor(l_bend), angle=_torch.tensor(theta), name="b"
            ),
            _cheetah.Drift(length=_torch.tensor(l_drift), name="d1"),
        ]
    )
    r_ch = seg.first_order_transfer_map(
        _torch.tensor(1.0e9), _cheetah.Species("electron")
    )
    r16_ch = float(r_ch[0, 5].item())

    # Elegant side: run the pipeline's simulate_design_full and read the
    # exit entry's matrix_R_cumulative[0][5]. This is the SAME accessor
    # LLM-written momentum-resolution objectives use in production, so a
    # failure here directly maps to a broken objective.
    el_out = simulate_design_full(beam, lattice, backend="elegant")
    assert isinstance(el_out, ElegantOutput)
    assert el_out.result.status == "ok"
    r16_el = el_out.per_element_full[-1].matrix_R_cumulative[0][5]

    # Both backends must match the closed form (tight — first-order linear
    # optics is analytic in both codes for CSBEND/Dipole).
    assert r16_ch == pytest.approx(
        expected_r16, rel=1e-5
    ), f"Cheetah R_16={r16_ch!r} vs analytical {expected_r16!r}"
    assert r16_el == pytest.approx(
        expected_r16, rel=1e-4
    ), f"Elegant R_16={r16_el!r} vs analytical {expected_r16!r}"
    # And each other (loose to account for the small tolerance gap above —
    # if both hit analytical they hit each other by construction).
    assert r16_ch == pytest.approx(
        r16_el, rel=1e-4
    ), f"Cheetah R_16={r16_ch!r} vs Elegant R_16={r16_el!r}"
