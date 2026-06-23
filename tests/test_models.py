import pytest
from pydantic import ValidationError

from agentic_accelerator_design.config import load_request_yaml
from agentic_accelerator_design.models import (
    Cavity,
    DesignRequest,
    Dipole,
    Drift,
    LatticeDesign,
    Quadrupole,
    Sextupole,
)


def test_sample_request_validates():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))

    request = DesignRequest.model_validate(data)

    assert request.template.name == "fixed_fodo"
    assert set(request.variables) == {"qf_k1", "qd_k1"}
    assert request.initial_parameters == {"qf_k1": 2.0, "qd_k1": -2.0}


def test_rejects_invalid_fodo_polarity(sample_data):
    sample_data["variables"]["qd_k1"]["upper"] = 1.0

    with pytest.raises(ValueError, match="defocusing polarity"):
        DesignRequest.model_validate(sample_data)


def test_rejects_nonpositive_beta_target(sample_data):
    sample_data["target"]["beta_x_m"] = 0.0

    with pytest.raises(ValueError):
        DesignRequest.model_validate(sample_data)


@pytest.fixture
def sample_data():
    data = load_request_yaml(__import__("pathlib").Path("samples/fodo_twiss_beta.yaml"))
    return data


def test_lattice_design_routes_elements_by_kind():
    lattice = LatticeDesign.model_validate(
        {
            "name": "FODO+sext cell",
            "elements": [
                {"kind": "drift", "name": "D1", "length_m": 0.5},
                {
                    "kind": "quadrupole",
                    "name": "QF",
                    "length_m": 0.2,
                    "k1_1_per_m2": 3.0,
                },
                {
                    "kind": "sextupole",
                    "name": "SF",
                    "length_m": 0.1,
                    "k2_1_per_m3": 50.0,
                },
                {
                    "kind": "dipole",
                    "name": "B1",
                    "length_m": 1.0,
                    "bend_angle_rad": 0.05,
                },
                {
                    "kind": "cavity",
                    "name": "RF1",
                    "length_m": 0.3,
                    "voltage_V": 1.0e6,
                    "frequency_Hz": 1.3e9,
                },
            ],
        }
    )

    assert isinstance(lattice.elements[0], Drift)
    assert isinstance(lattice.elements[1], Quadrupole)
    assert isinstance(lattice.elements[2], Sextupole)
    assert isinstance(lattice.elements[3], Dipole)
    assert isinstance(lattice.elements[4], Cavity)
    assert lattice.elements[1].k1_1_per_m2 == 3.0
    assert lattice.elements[3].bend_angle_rad == 0.05


def test_lattice_design_total_length_sums_elements():
    lattice = LatticeDesign.model_validate(
        {
            "name": "x",
            "elements": [
                {"kind": "drift", "name": "D1", "length_m": 0.5},
                {
                    "kind": "quadrupole",
                    "name": "QF",
                    "length_m": 0.2,
                    "k1_1_per_m2": 3.0,
                },
                {"kind": "drift", "name": "D2", "length_m": 0.3},
            ],
        }
    )

    assert lattice.total_length_m == pytest.approx(1.0)


def test_lattice_design_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        LatticeDesign.model_validate(
            {
                "name": "x",
                "elements": [{"kind": "wiggler", "name": "W1", "length_m": 1.0}],
            }
        )


def test_quadrupole_rejects_initial_below_planner_supplied_min():
    with pytest.raises(ValidationError, match="k1_1_per_m2_min"):
        Quadrupole(
            name="QF",
            length_m=0.2,
            k1_1_per_m2=0.5,
            k1_1_per_m2_min=1.0,
        )


def test_quadrupole_rejects_initial_above_planner_supplied_max():
    with pytest.raises(ValidationError, match="k1_1_per_m2_max"):
        Quadrupole(
            name="QF",
            length_m=0.2,
            k1_1_per_m2=5.0,
            k1_1_per_m2_max=3.0,
        )


def test_sextupole_rejects_min_not_less_than_max():
    with pytest.raises(ValidationError, match="strictly less than"):
        Sextupole(
            name="SF",
            length_m=0.1,
            k2_1_per_m3=10.0,
            k2_1_per_m3_min=5.0,
            k2_1_per_m3_max=5.0,
        )


def test_cavity_validates_both_voltage_and_phase_bound_pairs():
    with pytest.raises(ValidationError, match="phase_rad"):
        Cavity(
            name="RF1",
            length_m=0.3,
            voltage_V=1.0e6,
            frequency_Hz=1.3e9,
            phase_rad=2.0,
            phase_rad_max=1.0,
        )


def test_lattice_design_rejects_missing_required_field():
    with pytest.raises(ValidationError):
        LatticeDesign.model_validate(
            {
                "name": "x",
                "elements": [
                    {"kind": "quadrupole", "name": "QF", "length_m": 0.2},
                ],
            }
        )
