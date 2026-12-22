import pytest
from pydantic import ValidationError

from agentic_accelerator_design.models import (
    BeamDescription,
    BeamFileReference,
    BeamInput,
    Cavity,
    Dipole,
    Drift,
    LatticeDesign,
    ParsedRequirements,
    PeriodicSolution,
    Quadrupole,
    Sextupole,
    TwissPlane,
    resolved_beam,
)


def _minimal_beam() -> BeamInput:
    return BeamInput(
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )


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


# ---------------------------------------------------------------------------
# New-shape schema (goal + incoming + loose free-text lists)
# ---------------------------------------------------------------------------


def test_beam_source_discriminates_between_described_file_and_periodic():
    described = BeamDescription.model_validate(
        {"kind": "described", "beam": _minimal_beam().model_dump()}
    )
    file_ref = BeamFileReference.model_validate(
        {"kind": "file", "path": "/tmp/beam.dat"}
    )
    periodic = PeriodicSolution.model_validate({"kind": "periodic"})
    assert described.beam.energy_eV == 1.0e9
    assert file_ref.path == "/tmp/beam.dat"
    assert periodic.kind == "periodic"


def test_parsed_requirements_accepts_loose_free_text_lists():
    """The whole point of the pivot: objectives/constraints/available_elements
    take arbitrary strings so the LLM has full freedom at parse time.
    Structural validation happens at the transformation boundary
    (optimization.derive_bo_objectives, planner.derive_lattice_constraints),
    not here."""
    req = ParsedRequirements(
        goal="design a FODO cell that matches beta=3 at exit",
        incoming=BeamDescription(beam=_minimal_beam()),
        objectives=[
            "match beta_x = 3.0 m at exit",
            "keep the beam collimated through the cell",
        ],
        constraints=["exactly 2 quadrupoles", "no dipoles", "total length < 3 m"],
        available_elements=["quadrupole", "drift"],
    )
    assert req.goal.startswith("design a FODO")
    assert isinstance(req.incoming, BeamDescription)
    assert req.objectives == [
        "match beta_x = 3.0 m at exit",
        "keep the beam collimated through the cell",
    ]
    assert req.constraints[0] == "exactly 2 quadrupoles"
    assert req.available_elements == ["quadrupole", "drift"]


def test_parsed_requirements_defaults_lists_to_empty():
    """The minimum viable request: just goal + incoming."""
    req = ParsedRequirements(
        goal="just focus the beam",
        incoming=BeamDescription(beam=_minimal_beam()),
    )
    assert req.objectives == []
    assert req.constraints == []
    assert req.available_elements == []


def test_parsed_requirements_rejects_when_goal_missing():
    with pytest.raises(ValidationError):
        ParsedRequirements(incoming=BeamDescription(beam=_minimal_beam()))


def test_parsed_requirements_rejects_when_incoming_missing():
    with pytest.raises(ValidationError):
        ParsedRequirements(goal="x")


def test_resolved_beam_returns_beam_for_described():
    req = ParsedRequirements(goal="x", incoming=BeamDescription(beam=_minimal_beam()))
    assert resolved_beam(req).energy_eV == 1.0e9


def test_resolved_beam_raises_for_periodic():
    """Periodic requests have no beam to resolve — the pipeline must handle
    the periodic case explicitly rather than accidentally simulating with a
    fabricated fallback beam."""
    req = ParsedRequirements(goal="x", incoming=PeriodicSolution())
    with pytest.raises(ValueError, match="periodic"):
        resolved_beam(req)


def test_periodic_solution_defaults_to_electron_1gev():
    """PeriodicSolution() with no args should validate; the defaults give
    the most common ring case (1 GeV electron storage ring) so most call
    sites can construct it without spelling out particle + energy."""
    p = PeriodicSolution()
    assert p.particle == "electron"
    assert p.energy_eV == 1.0e9


def test_periodic_solution_accepts_explicit_particle_and_energy():
    p = PeriodicSolution(particle="positron", energy_eV=6.0e9)
    assert p.particle == "positron"
    assert p.energy_eV == 6.0e9


def test_periodic_solution_rejects_non_positive_energy():
    with pytest.raises(ValidationError):
        PeriodicSolution(energy_eV=0.0)
    with pytest.raises(ValidationError):
        PeriodicSolution(energy_eV=-1.0)


def test_synthetic_beam_from_periodic_carries_particle_and_energy():
    """The pipeline uses synthetic_beam_from_periodic for unit conversions
    and planner physics on periodic runs. It MUST carry the periodic
    request's particle + energy verbatim; Twiss / emittance in the return
    are dummy values Elegant's matched=1 path ignores."""
    from agentic_accelerator_design.models import synthetic_beam_from_periodic

    beam = synthetic_beam_from_periodic(
        PeriodicSolution(particle="proton", energy_eV=7.0e12)
    )
    assert beam.particle == "proton"
    assert beam.energy_eV == 7.0e12
    # Twiss/emittance are placeholders — assert they exist and are finite,
    # not any specific value. Downstream code that reads them for periodic
    # runs is a bug we want to surface via `synthetic_beam_from_periodic`'s
    # docstring, not via clever placeholder values.
    assert beam.twiss_x.beta_m > 0
    assert beam.twiss_y.beta_m > 0
    assert beam.emittance_x_normalized_m_rad > 0
    assert beam.emittance_y_normalized_m_rad > 0


def test_resolved_beam_raises_for_unresolved_file_reference():
    """A file reference at simulation time means the ingestion layer failed
    to convert the file to a described beam — that's a bug, not a caller
    error; the RuntimeError makes it obvious in traceback."""
    req = ParsedRequirements(goal="x", incoming=BeamFileReference(path="/tmp/nope.h5"))
    with pytest.raises(RuntimeError, match="ingestion layer"):
        resolved_beam(req)


def test_profile_only_preview_and_waist_resolution():
    req = ParsedRequirements.model_validate(
        {
            "goal": "Measure at exit",
            "incoming": {
                "kind": "gaussian_profile",
                "rms_radius_m": 1e-3,
                "bunch_length_m": 299792458e-12,
            },
        }
    )
    assert "twiss_x" not in req.model_dump()["incoming"]
    with pytest.raises(
        ValueError, match="particle species.*kinetic energy.*divergence"
    ):
        resolved_beam(req)
    req.incoming.particle = "electron"
    req.incoming.energy_eV = 5e6
    req.incoming.sigma_xp_rad = 1e-3
    req.incoming.sigma_yp_rad = 2e-3
    beam = resolved_beam(req)
    assert beam.twiss_x.beta_m == pytest.approx(2**-0.5)
    assert beam.twiss_y.beta_m == pytest.approx(0.5 * beam.twiss_x.beta_m)
    assert beam.emittance_y_normalized_m_rad == pytest.approx(
        2 * beam.emittance_x_normalized_m_rad
    )
    assert beam.bunch_length_m == req.incoming.bunch_length_m
