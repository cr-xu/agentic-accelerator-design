"""End-to-end ElegantBackend tests. Skipped when elegant / soliday.sdds absent."""

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Dipole,
    Drift,
    LatticeDesign,
    Marker,
    Monitor,
    Quadrupole,
    Sextupole,
    TwissPlane,
)
from agentic_accelerator_design.simulation import simulate_design, simulate_design_full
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


def test_elegant_output_carries_widened_per_element_view():
    """ElegantOutput.per_element_full exposes ψ, η', name, kind — fields the
    flat TwissPoint drops but which Elegant's twiss SDDS writes for free.
    LLM-written objective functions read these for per-element phase and
    per-name lookups."""
    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import (
        ElegantOutput,
        ElegantPerElement,
    )

    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="quad-drift",
        description="one quad + one drift",
        elements=[
            Quadrupole(name="qf", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="d1", length_m=0.5),
        ],
    )
    output = simulate_design_full(beam, lattice, backend="elegant")
    assert isinstance(output, ElegantOutput)
    assert output.result.status == "ok"
    # Every row in the twiss SDDS becomes an ElegantPerElement.
    assert len(output.per_element_full) == len(output.result.per_element)
    for entry in output.per_element_full:
        assert isinstance(entry, ElegantPerElement)
        # Widened fields at least populate as floats (0.0 when the SDDS
        # didn't carry them, real values when it did).
        assert isinstance(entry.psi_x, float)
        assert isinstance(entry.psi_y, float)
        assert isinstance(entry.dispersion_x_prime, float)
        assert isinstance(entry.dispersion_y_prime, float)
        # name / kind are strings — Elegant emits ElementName / ElementType
        # for every row so at least the post-element entries should be non-empty.
        assert isinstance(entry.name, str)
        assert isinstance(entry.kind, str)
    # At least one row should have picked up the quad's name (Elegant tacks
    # a `_<occurrence>` suffix, so match on the prefix).
    names_seen = {e.name for e in output.per_element_full}
    assert any(n.upper().startswith("QF") for n in names_seen), names_seen


def test_elegant_output_carries_cumulative_transfer_matrix():
    """ElegantOutput.per_element_full[i].matrix_R_cumulative is the 6×6
    linear transfer matrix from beamline origin to element i. First row
    is identity; a downstream drift makes R_12 = drift length. This is
    the seam LLM-written momentum-resolution objectives read for R_16."""
    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import (
        ElegantOutput,
    )

    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="two-drifts",
        description="one 1 m drift then another 1 m drift",
        elements=[
            Drift(name="d1", length_m=1.0),
            Drift(name="d2", length_m=1.0),
        ],
    )
    output = simulate_design_full(beam, lattice, backend="elegant")
    assert isinstance(output, ElegantOutput)
    assert output.result.status == "ok"
    entries = output.per_element_full
    # Every element boundary got a matrix (three: _BEG_, after d1, after d2).
    for e in entries:
        assert e.matrix_R_cumulative is not None
        assert len(e.matrix_R_cumulative) == 6
        for row in e.matrix_R_cumulative:
            assert len(row) == 6
    # Initial row is the identity matrix (Elegant convention for s=0).
    identity = entries[0].matrix_R_cumulative
    for i in range(6):
        for j in range(6):
            expected = 1.0 if i == j else 0.0
            assert abs(identity[i][j] - expected) < 1e-9, (i, j, identity[i][j])
    # After 2 m of drift: R_12 (x' → x coupling) = 2.0 m.
    end_matrix = entries[-1].matrix_R_cumulative
    assert abs(end_matrix[0][1] - 2.0) < 1e-6, end_matrix[0][1]


def test_elegant_r16_after_dipole_matches_analytical_and_dispersion():
    """R_16 after a sector bend followed by a drift has a closed-form value,
    and it must equal the dispersion Elegant writes to the twiss file —
    they're the same physical quantity, read through two independent SDDS
    export paths (elegant.mat parser vs twiss parser). If R_16 doesn't
    match η_x within tracking precision, either the matrix parser or the
    twiss parser is producing wrong numbers; a run whose LLM-written
    objective reads matrix_R_cumulative[0][5] for momentum resolution
    would then be silently mis-scored.

    Analytical R_16 for one sector dipole (length L, angle θ, radius
    ρ=L/θ) followed by a drift of length d, with entrance η_x=η'_x=0:

        R_16 = ρ * (1 - cos θ)  +  d * sin θ
    """
    import math

    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import (
        ElegantOutput,
    )

    theta = 0.01  # small angle so higher-order terms stay negligible
    l_bend = 1.0
    l_drift = 1.0
    rho = l_bend / theta
    expected_r16 = rho * (1.0 - math.cos(theta)) + l_drift * math.sin(theta)

    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="drift-bend-drift",
        description="drift → sector dipole → drift; exit R_16 has closed form",
        elements=[
            Drift(name="d0", length_m=0.5),
            Dipole(name="b", length_m=l_bend, bend_angle_rad=theta),
            Drift(name="d1", length_m=l_drift),
        ],
    )
    output = simulate_design_full(beam, lattice, backend="elegant")
    assert isinstance(output, ElegantOutput)
    assert output.result.status == "ok"

    exit_entry = output.per_element_full[-1]
    r16 = exit_entry.matrix_R_cumulative[0][5]
    eta_x = exit_entry.dispersion_x_m

    # (1) R_16 matches analytical — tight tolerance because Elegant tracks
    # linear optics analytically for CSBEND at zeroth order.
    assert r16 == pytest.approx(
        expected_r16, rel=1e-4
    ), f"R_16={r16!r} vs analytical {expected_r16!r}"
    # (2) R_16 matches Elegant's own dispersion (self-consistency of the
    # two SDDS export paths). Loose tolerance because η_x's numerical
    # source integrates a slightly different quantity through Elegant's
    # twiss propagator; agreement at 1% confirms both parsers agree on
    # the same physics without demanding bit-for-bit identity.
    assert eta_x == pytest.approx(
        r16, rel=1e-2, abs=1e-6
    ), f"η_x={eta_x!r} vs R_16={r16!r}"


def test_elegant_matched_ring_populates_alpha_c_and_returns_periodic_twiss():
    """Ring / periodic-solution mode: matched=True in the Elegant call
    switches the backend to `&twiss_output matched=1` + `&closed_orbit`.
    A FODO cell that's stable as a ring produces:
      1. status='ok' — Elegant found the closed orbit + matched Twiss.
      2. Non-trivial β (matched values Elegant computed, NOT the placeholder
         β=1 we handed in via synthetic_beam_from_periodic).
      3. Ring-only twiss_scalars.alpha_c populated (matched=0 leaves this
         None) — the invariant that proves matched=1 actually ran.
    """
    from agentic_accelerator_design.models import (
        PeriodicSolution,
        synthetic_beam_from_periodic,
    )
    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import ElegantOutput

    # FODO cell: QF-drift-QD-drift, symmetric around QD → periodic in x AND y.
    k = 0.4
    l_quad = 0.5
    l_drift = 2.0
    cell = LatticeDesign(
        name="fodo-ring-cell",
        description="a symmetric FODO cell for a ring test",
        elements=[
            Quadrupole(name="qf", length_m=l_quad, k1_1_per_m2=k),
            Drift(name="d1", length_m=l_drift),
            Quadrupole(name="qd", length_m=l_quad, k1_1_per_m2=-k),
            Drift(name="d2", length_m=l_drift),
        ],
    )
    periodic = PeriodicSolution(particle="electron", energy_eV=1.0e9)
    beam = synthetic_beam_from_periodic(periodic)

    out = simulate_design_full(beam, cell, backend="elegant", matched=True)
    assert isinstance(out, ElegantOutput)
    assert (
        out.result.status == "ok"
    ), f"matched=1 run failed: {out.result.error} (warnings: {out.result.warnings})"

    # The matched β Elegant returns must be its own solution, NOT the β=1
    # placeholder we handed in. Anything larger than the placeholder proves
    # the closed-form periodic solve fired.
    exit_beta = out.result.outgoing.beta_x_m
    assert exit_beta > 1.5, (
        f"outgoing β_x={exit_beta!r} suggests the placeholder input "
        "leaked into the output instead of the matched value"
    )
    assert out.result.outgoing.beta_y_m > 1.5

    # Ring-only twiss_scalars: momentum_compaction (α_c) is populated
    # ONLY on matched=1 runs — transport-line runs leave it None. This is
    # the strongest single-value proof that the matched path actually ran.
    assert out.twiss_scalars is not None
    assert out.twiss_scalars.momentum_compaction is not None
    import math

    assert math.isfinite(out.twiss_scalars.momentum_compaction)


def test_cheetah_rejects_matched_mode_with_notimplementederror():
    """Cheetah has no closed-orbit / matched-Twiss solver. Calling into it
    with matched=True must raise NotImplementedError with a clear pointer
    to the routing policy — not silently degrade or produce garbage."""
    import pytest as _pytest

    from agentic_accelerator_design.models import (
        PeriodicSolution,
        synthetic_beam_from_periodic,
    )
    from agentic_accelerator_design.simulation import simulate_design_full

    periodic = PeriodicSolution()
    beam = synthetic_beam_from_periodic(periodic)
    cell = LatticeDesign(
        name="dummy",
        elements=[Drift(name="d", length_m=1.0)],
    )
    with _pytest.raises(NotImplementedError, match="matched=True"):
        simulate_design_full(beam, cell, backend="cheetah", matched=True)


def test_elegant_output_carries_twiss_scalars():
    """ElegantOutput.twiss_scalars carries the whole-line SDDS parameters
    (tunes, ξ, α_c, damping) — a transport-line run (matched=0) still
    populates ν and phase-derived ξ; ring-only fields (ex0, U0, damping
    times) may stay None, and objectives that read them should guard."""
    from agentic_accelerator_design.simulation import simulate_design_full
    from agentic_accelerator_design.simulation_backends.output import (
        ElegantOutput,
        ElegantTwissScalars,
    )

    beam = _electron_beam(beta=5.0)
    lattice = LatticeDesign(
        name="quad-drift",
        description="one quad + one drift",
        elements=[
            Quadrupole(name="qf", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="d1", length_m=0.5),
        ],
    )
    output = simulate_design_full(beam, lattice, backend="elegant")
    assert isinstance(output, ElegantOutput)
    assert isinstance(output.twiss_scalars, ElegantTwissScalars)
    # nu_x / nu_y populate for any transport line (Elegant writes them as
    # accumulated phase / 2π); non-None + finite is the invariant.
    assert output.twiss_scalars.nu_x is not None
    assert output.twiss_scalars.nu_y is not None
    import math

    assert math.isfinite(output.twiss_scalars.nu_x)
    assert math.isfinite(output.twiss_scalars.nu_y)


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


def test_rfdf_zero_crossing_has_longitudinal_transverse_coupling():
    from agentic_accelerator_design.models import TransverseDeflectingCavity

    beam = _electron_beam()
    lattice = LatticeDesign(
        name="line",
        elements=[
            TransverseDeflectingCavity(
                name="TDC", length_m=0, voltage_V=1e6, frequency_Hz=1e9, phase_rad=0
            ),
            Drift(name="D", length_m=0.1),
        ],
    )
    out = simulate_design_full(beam, lattice, backend="elegant")
    assert out.result.status == "ok", out.result.error
    assert not out.result.warnings
    matrix = out.per_element_full[-1].matrix_R_cumulative
    assert abs(matrix[1][4]) > 1e-3
    assert abs(matrix[5][0]) > 1e-3
