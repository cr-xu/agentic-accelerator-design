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
    REST_MASS_eV,
    FodoSimulation,
    beta_loss,
    build_simulation_spec,
    simulate_design,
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


def test_simulate_design_detects_diverged_beam():
    pytest.importorskip("cheetah")
    lattice = LatticeDesign(
        name="over-focused",
        elements=[
            Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=500.0),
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
