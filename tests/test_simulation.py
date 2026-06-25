import math

import pytest

from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import (
    BeamInput,
    Cavity,
    DesignRequest,
    Dipole,
    Drift,
    HorizontalCorrector,
    LatticeDesign,
    Marker,
    Monitor,
    Octupole,
    Quadrupole,
    Sextupole,
    Solenoid,
    TargetBeta,
    TwissPlane,
    VerticalCorrector,
)
from agentic_accelerator_design.simulation import (
    FodoSimulation,
    REST_MASS_eV,
    augment_lattice_units,
    beta_loss,
    build_simulation_spec,
    corrector_field_integral_to_angle,
    field_to_bend_angle,
    gradient_to_k1,
    magnetic_rigidity_T_m,
    momentum_eV_over_c,
    octupole_gradient_to_k3,
    sextupole_gradient_to_k2,
    simulate_design,
    solenoid_field_to_k,
    total_energy_eV,
)


def test_beta_loss_is_zero_at_target():
    target = TargetBeta(beta_x_m=3.0, beta_y_m=4.0)

    assert beta_loss(3.0, 4.0, target) == 0.0


def test_build_simulation_spec_has_fodo_elements(sample_request):
    spec = build_simulation_spec(sample_request)

    assert [element["name"] for element in spec.lattice_metadata["elements"]] == [
        "D1",
        "QF",
        "D2",
        "QD",
        "D3",
    ]


def test_cheetah_evaluation_is_finite(sample_request):
    pytest.importorskip("cheetah")
    result = FodoSimulation(sample_request).evaluate(sample_request.initial_parameters)

    assert result.beta_x_m > 0
    assert result.beta_y_m > 0
    assert result.beta_loss >= 0


@pytest.fixture
def sample_request():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    return DesignRequest.model_validate(data)


def _proton_beam(beta: float = 2.0) -> BeamInput:
    return BeamInput(
        particle="proton",
        energy_eV=1.0e8,
        twiss_x=TwissPlane(beta_m=beta),
        twiss_y=TwissPlane(beta_m=beta),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def test_total_energy_adds_species_rest_mass():
    assert total_energy_eV("proton", 0.0) == pytest.approx(REST_MASS_eV["proton"])
    assert total_energy_eV("electron", 1.0e8) == pytest.approx(
        1.0e8 + REST_MASS_eV["electron"]
    )


def test_total_energy_rejects_unknown_species():
    with pytest.raises(ValueError):
        total_energy_eV("muon", 1.0e8)


def test_momentum_rejects_total_at_or_below_rest_mass():
    rest = REST_MASS_eV["proton"]
    with pytest.raises(ValueError):
        momentum_eV_over_c(rest, "proton")


def test_momentum_for_relativistic_proton():
    total = total_energy_eV("proton", 1.0e8)
    p = momentum_eV_over_c(total, "proton")
    expected = math.sqrt(total * total - REST_MASS_eV["proton"] ** 2)
    assert p == pytest.approx(expected, rel=1e-12)


def test_rigidity_matches_textbook_for_1gev_per_c_proton():
    rest = REST_MASS_eV["proton"]
    total = math.sqrt(rest * rest + 1.0e9 * 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    assert bro == pytest.approx(1.0 / 0.299792458, rel=1e-9)


def test_gradient_to_k1_falls_with_higher_energy():
    low = total_energy_eV("proton", 1.0e8)
    high = total_energy_eV("proton", 1.0e10)
    k1_low = gradient_to_k1(1.0, low, "proton")
    k1_high = gradient_to_k1(1.0, high, "proton")
    assert k1_low > k1_high > 0


def test_field_to_bend_angle_round_trips_through_rigidity():
    total = total_energy_eV("proton", 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    angle = field_to_bend_angle(
        field_T=1.5, length_m=0.4, total_energy_eV=total, particle="proton"
    )
    assert angle == pytest.approx(1.5 * 0.4 / bro, rel=1e-12)


def test_sextupole_conversion_uses_same_rigidity_as_quad():
    total = total_energy_eV("proton", 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    k2 = sextupole_gradient_to_k2(10.0, total, "proton")
    assert k2 == pytest.approx(10.0 / bro, rel=1e-12)


def test_simulate_design_drift_only_grows_beta_quadratically():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(name="drift", elements=[Drift(name="D1", length_m=2.0)])

    result = simulate_design(_proton_beam(beta=2.0), lattice)

    assert result.status == "ok"
    assert result.total_length_m == pytest.approx(2.0)
    assert len(result.per_element) == 2
    assert result.outgoing.beta_x_m > result.incoming.beta_x_m
    assert result.outgoing.beta_x_m == pytest.approx(2.0 + (2.0**2) / 2.0, rel=1e-3)


def test_simulate_design_handles_all_element_kinds():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="zoo",
        elements=[
            Drift(name="D0", length_m=0.1),
            Quadrupole(name="QF", length_m=0.1, k1_1_per_m2=0.1),
            Sextupole(name="S1", length_m=0.05, k2_1_per_m3=0.0),
            Octupole(name="O1", length_m=0.05, k3_1_per_m4=0.0),
            Dipole(name="B1", length_m=0.2, bend_angle_rad=0.01),
            Solenoid(name="SOL", length_m=0.1, k_1_per_m=0.0),
            Cavity(name="CAV", length_m=0.1, voltage_V=0.0, frequency_Hz=1.3e9),
            HorizontalCorrector(name="HC1", length_m=0.0, angle_rad=0.0),
            VerticalCorrector(name="VC1", length_m=0.0, angle_rad=0.0),
            Monitor(name="BPM1", length_m=0.0),
            Marker(name="END", length_m=0.0),
        ],
    )

    result = simulate_design(_proton_beam(), lattice)

    assert result.status == "ok"
    assert len(result.per_element) == len(lattice.elements) + 1


def test_simulate_design_accepts_physical_units_equivalent_to_normalized():
    pytest.importorskip("cheetah")
    beam = _proton_beam(beta=2.0)
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    gradient = 0.5
    k1 = gradient_to_k1(gradient, total_e, beam.particle)

    lat_normalized = LatticeDesign(
        name="norm",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=k1),
            Drift(name="D2", length_m=0.5),
        ],
    )
    lat_physical = LatticeDesign(
        name="phys",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.3, gradient_T_per_m=gradient),
            Drift(name="D2", length_m=0.5),
        ],
    )

    r1 = simulate_design(beam, lat_normalized)
    r2 = simulate_design(beam, lat_physical)

    assert r1.status == "ok" and r2.status == "ok"
    assert r1.outgoing.beta_x_m == pytest.approx(r2.outgoing.beta_x_m, rel=1e-9)
    assert r1.outgoing.beta_y_m == pytest.approx(r2.outgoing.beta_y_m, rel=1e-9)


def test_quadrupole_validator_rejects_missing_strength():
    with pytest.raises(Exception):
        Quadrupole(name="QF", length_m=0.3)


def test_dipole_validator_rejects_missing_bend():
    with pytest.raises(Exception):
        Dipole(name="B1", length_m=0.5)


def test_sextupole_validator_rejects_missing_strength():
    with pytest.raises(Exception):
        Sextupole(name="S1", length_m=0.1)


def test_augment_lattice_fills_missing_physical_for_quad_emitted_normalized():
    beam = _proton_beam()
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rho = magnetic_rigidity_T_m(total_e, beam.particle)
    lat = LatticeDesign(
        name="t",
        elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=0.7)],
    )

    out = augment_lattice_units(beam, lat)

    q = out.elements[0]
    assert q.k1_1_per_m2 == 0.7
    assert q.gradient_T_per_m == pytest.approx(0.7 * rho, rel=1e-12)


def test_augment_lattice_fills_missing_normalized_for_dipole_emitted_physical():
    beam = _proton_beam()
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    expected_angle = field_to_bend_angle(0.5, 0.4, total_e, beam.particle)
    lat = LatticeDesign(
        name="t",
        elements=[Dipole(name="B1", length_m=0.4, field_T=0.5)],
    )

    out = augment_lattice_units(beam, lat)

    d = out.elements[0]
    assert d.field_T == 0.5
    assert d.bend_angle_rad == pytest.approx(expected_angle, rel=1e-12)


def test_octupole_helper_matches_rigidity_division():
    total = total_energy_eV("proton", 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    assert octupole_gradient_to_k3(50.0, total, "proton") == pytest.approx(50.0 / bro)


def test_solenoid_helper_uses_factor_of_two_in_denominator():
    total = total_energy_eV("proton", 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    assert solenoid_field_to_k(0.4, total, "proton") == pytest.approx(0.4 / (2.0 * bro))


def test_corrector_helper_matches_dipole_angle_formula():
    total = total_energy_eV("proton", 1.0e9)
    bro = magnetic_rigidity_T_m(total, "proton")
    assert corrector_field_integral_to_angle(0.01, total, "proton") == pytest.approx(
        0.01 / bro
    )


def test_augment_lattice_fills_missing_physical_for_octupole_solenoid_corrector():
    beam = _proton_beam()
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rho = magnetic_rigidity_T_m(total_e, beam.particle)
    lat = LatticeDesign(
        name="t",
        elements=[
            Octupole(name="O1", length_m=0.1, k3_1_per_m4=50.0),
            Solenoid(name="SOL", length_m=0.3, k_1_per_m=0.5),
            HorizontalCorrector(name="HC", length_m=0.0, angle_rad=5.0e-5),
        ],
    )

    out = augment_lattice_units(beam, lat)

    assert out.elements[0].gradient3_T_per_m3 == pytest.approx(50.0 * rho)
    assert out.elements[1].field_T == pytest.approx(0.5 * 2.0 * rho)
    assert out.elements[2].field_integral_T_m == pytest.approx(5.0e-5 * rho)


def test_augment_lattice_fills_missing_normalized_from_physical_for_new_kinds():
    beam = _proton_beam()
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    lat = LatticeDesign(
        name="t",
        elements=[
            Octupole(name="O1", length_m=0.1, gradient3_T_per_m3=20.0),
            Solenoid(name="SOL", length_m=0.3, field_T=0.4),
            VerticalCorrector(name="VC", length_m=0.0, field_integral_T_m=1.0e-4),
        ],
    )

    out = augment_lattice_units(beam, lat)

    assert out.elements[0].k3_1_per_m4 == pytest.approx(
        octupole_gradient_to_k3(20.0, total_e, beam.particle)
    )
    assert out.elements[1].k_1_per_m == pytest.approx(
        solenoid_field_to_k(0.4, total_e, beam.particle)
    )
    assert out.elements[2].angle_rad == pytest.approx(
        corrector_field_integral_to_angle(1.0e-4, total_e, beam.particle)
    )


def test_augment_lattice_leaves_already_dual_populated_elements_alone():
    beam = _proton_beam()
    lat = LatticeDesign(
        name="t",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=0.7, gradient_T_per_m=1.0),
        ],
    )

    out = augment_lattice_units(beam, lat)

    q = out.elements[0]
    assert q.k1_1_per_m2 == 0.7
    assert q.gradient_T_per_m == 1.0


def test_simulate_design_detects_diverged_beam():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="over-focused",
        # Wildly over-strong quad — ParticleBeam picks up nan/inf on the
        # sample moments under tracking. The earlier ParameterBeam-era
        # threshold (k1=500) is no longer divergent enough.
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=5000.0),
            Drift(name="D1", length_m=1.0),
        ],
    )

    result = simulate_design(_proton_beam(), lattice)

    assert result.status == "failed"
    assert result.error is not None
    assert "QF" in result.error or "diverged" in result.error
    assert not math.isfinite(result.outgoing.beta_x_m) or not math.isfinite(
        result.outgoing.beta_y_m
    )


def test_simulate_design_populates_dispersion_through_dipole():
    """Per-element dispersion must be populated on TwissPoint after a Dipole
    so the chromaticity metric and planner-guard have a real eta_x to read."""
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="dispersive",
        elements=[
            Drift(name="D0", length_m=0.2),
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=1.0),
        ],
    )
    beam = BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        energy_spread=1.0e-3,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )
    result = simulate_design(beam, lattice, seed=11, num_particles=2000)
    assert result.status == "ok"
    # Entry-of-lattice dispersion is zero; exit must be nonzero after the bend.
    assert result.incoming.dispersion_x_m == pytest.approx(0.0, abs=1e-3)
    assert abs(result.outgoing.dispersion_x_m) > 0.05


def test_simulate_design_is_deterministic_with_seed():
    """Two simulate_design calls with the same seed produce bit-identical Twiss."""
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
    beam = _proton_beam(beta=5.0)

    r1 = simulate_design(beam, lattice, seed=42)
    r2 = simulate_design(beam, lattice, seed=42)

    assert r1.status == "ok" and r2.status == "ok"
    assert len(r1.per_element) == len(r2.per_element)
    for p1, p2 in zip(r1.per_element, r2.per_element):
        assert p1.beta_x_m == p2.beta_x_m
        assert p1.beta_y_m == p2.beta_y_m
        assert p1.alpha_x == p2.alpha_x
        assert p1.alpha_y == p2.alpha_y


def test_simulate_design_sextupole_second_order_produces_chromatic_effect():
    """A Sextupole placed downstream of a Dipole (so it sees real dispersion)
    visibly shifts the exit Twiss vs the same lattice with k2=0. The chromatic
    kick scales as k2 * eta_x * sigma_p, so a dipole upstream is required —
    on a pure FODO with no dispersion, even k2=1000 has no measurable effect.
    Under the previous tracking_method='linear' override this was identically
    zero in every configuration."""
    pytest.importorskip("cheetah")

    def lattice_with_sext(k2: float) -> LatticeDesign:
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

    beam = BeamInput(
        particle="electron",
        energy_eV=1.0e8,
        energy_spread=1.0e-2,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )
    r0 = simulate_design(beam, lattice_with_sext(0.0), seed=7, num_particles=4000)
    r1 = simulate_design(beam, lattice_with_sext(500.0), seed=7, num_particles=4000)

    assert r0.status == "ok" and r1.status == "ok"
    rel_dx = abs(r1.outgoing.beta_x_m - r0.outgoing.beta_x_m) / r0.outgoing.beta_x_m
    rel_dy = abs(r1.outgoing.beta_y_m - r0.outgoing.beta_y_m) / r0.outgoing.beta_y_m
    assert max(rel_dx, rel_dy) > 0.05


def test_simulate_design_noise_floor_with_sextupole_below_five_percent():
    """At the default num_particles, the sample-moment beta on a sextupole-in-
    dispersion lattice with energy spread must be stable enough across
    independent particle realizations that BO can resolve chromatic signals
    well above this floor. This is the canary that tells us if num_particles
    needs bumping for future commits.

    Threshold is 5%, not 2%, because we deliberately use a non-trivial
    dispersive lattice (dipole + sextupole + quad doublet) where second-order
    moments are intrinsically wider than on a linear FODO."""
    pytest.importorskip("cheetah")
    import statistics

    lattice = LatticeDesign(
        name="x",
        elements=[
            Dipole(name="B1", length_m=0.5, bend_angle_rad=0.1),
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=2.0),
            Drift(name="D2", length_m=0.3),
            Sextupole(name="SF", length_m=0.2, k2_1_per_m3=50.0),
            Drift(name="D3", length_m=0.3),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-2.0),
            Drift(name="D4", length_m=0.5),
        ],
    )
    beam = BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        energy_spread=1.0e-3,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )
    # Different seeds = different particle realizations; this exercises the
    # noise floor BO would actually see across consecutive evaluations.
    bx = [simulate_design(beam, lattice, seed=s).outgoing.beta_x_m for s in range(8)]
    mean = sum(bx) / len(bx)
    spread = statistics.pstdev(bx) / mean
    assert spread < 0.05, f"beta_x sample noise {spread:.3%} exceeds 5% floor"
