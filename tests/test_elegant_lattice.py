"""Pure-string tests for the .lte generator — no subprocess involved."""

import pytest

from agentic_accelerator_design.models import (
    BeamInput,
    Cavity,
    Dipole,
    Drift,
    LatticeDesign,
    Marker,
    Monitor,
    Octupole,
    Quadrupole,
    Sextupole,
    TwissPlane,
)
from agentic_accelerator_design.simulation_backends._elegant_lattice import (
    assign_unique_names,
    sanitize_identifier,
    write_lte,
)


def _electron_beam() -> BeamInput:
    return BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


def test_sanitize_replaces_illegal_chars_with_underscore():
    assert sanitize_identifier("Q1-x") == "Q1_X"
    assert sanitize_identifier("my quad") == "MY_QUAD"


def test_sanitize_prefixes_names_that_start_with_a_digit():
    assert sanitize_identifier("2ndquad").startswith("E_")


def test_sanitize_handles_empty_name():
    assert sanitize_identifier("") == "E"


def test_sanitize_caps_length_at_100_chars():
    long_name = "Q" * 250
    assert len(sanitize_identifier(long_name)) == 100


def test_assign_unique_names_suffixes_collisions_and_distinct_names():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[
            Drift(name="D", length_m=1.0),
            Drift(name="D", length_m=1.0),
            Drift(name="d", length_m=1.0),  # sanitizes to same base
            Drift(name="Other", length_m=1.0),
        ],
    )
    names = assign_unique_names(lattice)
    assert names == ["D_1", "D_2", "D_3", "OTHER_1"]
    assert len(set(names)) == len(names)  # every emitted name unique


def test_write_lte_emits_drift_definition_and_line_declaration():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[Drift(name="d1", length_m=2.5)],
    )
    body, warnings = write_lte(_electron_beam(), lattice)
    assert warnings == []
    assert "D1_1: DRIF,L=2.5" in body
    assert "LATTICE: LINE=(D1_1)" in body


def test_write_lte_quadrupole_uses_normalized_k1():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[Quadrupole(name="q1", length_m=0.2, k1_1_per_m2=1.5)],
    )
    body, _ = write_lte(_electron_beam(), lattice)
    assert "Q1_1: KQUAD,L=0.2,K1=1.5" in body


def test_write_lte_quadrupole_via_physical_field_gets_augmented_to_k1():
    # Physical-field-only input still emits K1 because augment_lattice_units
    # fills in the normalized field before the writer runs.
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[Quadrupole(name="q", length_m=0.5, gradient_T_per_m=2.0)],
    )
    body, _ = write_lte(_electron_beam(), lattice)
    assert "KQUAD" in body and "K1=" in body


def test_write_lte_dipole_emits_all_edge_and_gap_fields_with_half_gap():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[
            Dipole(
                name="B1",
                length_m=1.0,
                bend_angle_rad=0.1,
                edge_angle_in_rad=0.05,
                edge_angle_out_rad=-0.05,
                gap_m=0.04,
                fringe_field_integral=0.5,
            )
        ],
    )
    body, _ = write_lte(_electron_beam(), lattice)
    assert "CSBEND" in body
    assert "ANGLE=0.1" in body
    assert "E1=0.05" in body
    assert "E2=-0.05" in body
    # HGAP = full gap / 2 = 0.02
    assert "HGAP=0.02" in body
    assert "FINT=0.5" in body


def test_write_lte_sextupole_octupole_monitor_marker():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[
            Sextupole(name="S1", length_m=0.1, k2_1_per_m3=42.0),
            Octupole(name="O1", length_m=0.1, k3_1_per_m4=7.0),
            Monitor(name="BPM1", length_m=0.0),
            Marker(name="END", length_m=0.0),
        ],
    )
    body, warnings = write_lte(_electron_beam(), lattice)
    assert warnings == []
    assert "S1_1: KSEXT,L=0.1,K2=42" in body
    assert "O1_1: KOCT,L=0.1,K3=7" in body
    assert "BPM1_1: MONI,L=0" in body
    assert "END_1: MARK" in body


def test_write_lte_unsupported_kind_falls_back_to_drift_and_warns():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[
            Cavity(
                name="RF1",
                length_m=0.3,
                voltage_V=1.0e6,
                frequency_Hz=1.3e9,
            ),
        ],
    )
    body, warnings = write_lte(_electron_beam(), lattice)
    assert "RF1_1: DRIF,L=0.3" in body
    assert len(warnings) == 1
    assert "cavity" in warnings[0].lower()


def test_write_lte_line_lists_names_in_lattice_order():
    lattice = LatticeDesign(
        name="t",
        description="t",
        elements=[
            Drift(name="a", length_m=1.0),
            Quadrupole(name="b", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="c", length_m=1.0),
        ],
    )
    body, _ = write_lte(_electron_beam(), lattice)
    # Order preserved: A_1, B_1, C_1
    assert "LATTICE: LINE=(A_1,B_1,C_1)" in body
