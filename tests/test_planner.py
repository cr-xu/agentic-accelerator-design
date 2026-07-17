import json

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    LatticeDesign,
    NotesBundle,
    ParsedRequirements,
    Quadrupole,
    RetryAttempt,
    TwissPlane,
)
from agentic_accelerator_design.planner import (
    _extract_json,
    check_lattice_against_constraints,
    check_lattice_against_physics,
    derive_lattice_constraints,
    design_lattice,
    design_lattice_with_constraint_retry,
    extract_lattice_constraints,
)

CONFIG = LLMRuntimeConfig(
    model="provider/model",
    provider=None,
    api_key="secret",
    api_base="https://llm.example.test/v1",
)


def _requirements() -> ParsedRequirements:
    return ParsedRequirements(
        goal="Match a 100 MeV proton beam to beta=3m in both planes.",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="proton",
                energy_eV=1.0e8,
                twiss_x=TwissPlane(beta_m=2.0),
                twiss_y=TwissPlane(beta_m=2.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        constraints=["fodo cell"],
        notes=NotesBundle(),
    )


def _valid_design() -> dict:
    return {
        "name": "FODO cell",
        "description": "Single FODO cell matched to beta=3m.",
        "elements": [
            {"kind": "drift", "name": "D1", "length_m": 0.5},
            {
                "kind": "quadrupole",
                "name": "QF",
                "length_m": 0.3,
                "k1_1_per_m2": 2.0,
            },
            {"kind": "drift", "name": "D2", "length_m": 1.4},
            {
                "kind": "quadrupole",
                "name": "QD",
                "length_m": 0.3,
                "k1_1_per_m2": -2.0,
            },
            {"kind": "drift", "name": "D3", "length_m": 0.5},
        ],
    }


def test_design_lattice_returns_validated_model():
    def fake_completion(**kwargs):
        assert kwargs["model"] == "provider/model"
        assert kwargs["api_key"] == "secret"
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design = design_lattice(_requirements(), CONFIG, fake_completion)

    assert isinstance(design, LatticeDesign)
    assert design.name == "FODO cell"
    assert len(design.elements) == 5
    assert design.elements[1].kind == "quadrupole"
    assert design.elements[1].k1_1_per_m2 == 2.0
    assert design.total_length_m == pytest.approx(3.0)


def test_design_lattice_strips_markdown_fences():
    payload = json.dumps(_valid_design())

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]}

    design = design_lattice(_requirements(), CONFIG, fake_completion)

    assert design.elements[0].kind == "drift"


def test_design_lattice_raises_on_unknown_element_kind():
    bad = _valid_design()
    bad["elements"].append({"kind": "wiggler", "name": "W1", "length_m": 1.0})

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad)}}]}

    with pytest.raises(ValidationError):
        design_lattice(_requirements(), CONFIG, fake_completion)


def test_design_lattice_raises_on_missing_kind():
    bad = _valid_design()
    bad["elements"][0] = {"name": "D1", "length_m": 0.5}

    def fake_completion(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad)}}]}

    with pytest.raises(ValidationError):
        design_lattice(_requirements(), CONFIG, fake_completion)


def test_design_lattice_retry_prompt_carries_prior_attempt_and_reason():
    prior = RetryAttempt(
        attempt_index=1,
        lattice=LatticeDesign(
            name="failed FODO",
            elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0)],
        ),
        sim_status="ok",
        verdict_reason="Loss stuck at 12 — single quad cannot match both planes.",
        verdict_confidence="high",
    )
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=[prior])

    user_msg = captured["messages"][1]["content"]
    assert "PRIOR ATTEMPTS THAT FAILED" in user_msg
    assert "Attempt 1" in user_msg
    assert "single quad cannot match" in user_msg
    assert "meaningful topology changes" in user_msg


def test_design_lattice_omits_retry_block_when_no_prior_attempts():
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_requirements(), CONFIG, fake_completion)

    assert "PRIOR ATTEMPTS" not in captured["messages"][1]["content"]


# ---------------------------------------------------------------------------
# A1: physics-informed topology guidance + periodic-mode branch
# ---------------------------------------------------------------------------


def test_system_prompt_documents_physics_informed_topology_patterns():
    """The system prompt must teach the LLM the load-bearing physics patterns
    so it can pick a topology that actually reaches the objectives instead of
    producing something and letting BO fail. Each of these is called out
    explicitly in plan/LongTermDesign.md as a required design capability."""
    from agentic_accelerator_design.planner import _SYSTEM_PROMPT

    # Section header — the physics-informed topology block exists.
    assert "PHYSICS-INFORMED TOPOLOGY" in _SYSTEM_PROMPT

    # Each named physics pattern must appear so the LLM can reason about
    # which one applies to a given goal.
    for pattern in (
        "DISPERSION GENERATION",
        "CHICANE",
        "ACHROMAT",
        "MATCHED CELL",
        "FODO",
        "DAMPING PARTITIONS",
    ):
        assert pattern in _SYSTEM_PROMPT, f"missing physics pattern: {pattern}"

    # The dispersion rule must connect "needs dispersion" → "needs a dipole",
    # since chromaticity / R_16 / R_56 objectives are all downstream of that
    # single implication and the LLM otherwise emits sextupoles with nowhere
    # to work.
    assert "downstream of a" in _SYSTEM_PROMPT
    assert "Dipole" in _SYSTEM_PROMPT


def _periodic_requirements() -> ParsedRequirements:
    from agentic_accelerator_design.models import PeriodicSolution

    return ParsedRequirements(
        goal="Design a 7-BA cell for a 12-cell storage ring at 3 GeV.",
        incoming=PeriodicSolution(particle="electron", energy_eV=3.0e9),
        objectives=["equilibrium emittance below 100 pm·rad"],
        constraints=[],
        notes=NotesBundle(),
    )


def test_user_prompt_prepends_periodic_mode_block_for_periodic_requests():
    """When the request is periodic (PeriodicSolution incoming), the user
    prompt MUST include the PERIODIC MODE block BEFORE the schema+requirements
    so the LLM reasons about ring closure and the Elegant matched=1 solver
    while it reads the schema, not after."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_periodic_requirements(), CONFIG, fake_completion)

    user_msg = captured["messages"][1]["content"]
    assert "PERIODIC MODE" in user_msg
    # Closure constraint: bend angles must sum to 2π (or 2π/N for a cell).
    assert "close" in user_msg.lower()
    assert "bend_angle_rad" in user_msg
    # No-entrance-Twiss note: Elegant's matched=1 computes β/α — the LLM
    # shouldn't try to match β/α at the entrance.
    assert "matched=1" in user_msg
    # Ring-native objectives (α_c, U_0, damping times, ε_x^0) — the LLM
    # needs to know these become available for the objective function to read.
    assert "momentum compaction" in user_msg.lower() or "alpha_c" in user_msg
    # Periodic block appears BEFORE the schema block.
    periodic_idx = user_msg.index("PERIODIC MODE")
    schema_idx = user_msg.index("Schema:")
    assert periodic_idx < schema_idx


def test_user_prompt_omits_periodic_block_for_transport_requests():
    """A transport-line request (BeamDescription or BeamFileReference incoming)
    must NOT get the periodic block — the periodic guidance ('do not match
    β/α at the entrance') actively contradicts what a transport-line design
    needs to do."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(_requirements(), CONFIG, fake_completion)

    user_msg = captured["messages"][1]["content"]
    assert "PERIODIC MODE" not in user_msg


# ---------------------------------------------------------------------------
# A1: physics-sanity checker (check_lattice_against_physics)
# ---------------------------------------------------------------------------


def _lattice_from_kinds(*kinds_and_angles: tuple[str, float] | str) -> LatticeDesign:
    """Build a minimal LatticeDesign from a shorthand list. Each entry is
    either a kind string (drift/quadrupole/dipole) that uses safe defaults,
    or a (kind, bend_angle_rad) tuple for dipoles.

    Emits one element per entry with unique names so the lattice validates."""
    from agentic_accelerator_design.models import Dipole, Drift, Quadrupole

    elements = []
    for i, entry in enumerate(kinds_and_angles):
        if isinstance(entry, tuple):
            kind, angle = entry
        else:
            kind, angle = entry, None
        name = f"{kind[:2].upper()}{i}"
        if kind == "drift":
            elements.append(Drift(name=name, length_m=1.0))
        elif kind == "quadrupole":
            elements.append(
                Quadrupole(name=name, length_m=0.3, k1_1_per_m2=1.0)
            )
        elif kind == "dipole":
            elements.append(
                Dipole(
                    name=name,
                    length_m=1.0,
                    bend_angle_rad=angle if angle is not None else 0.01,
                )
            )
    return LatticeDesign(name="physics_test", elements=elements)


def _reqs_with_goal(goal: str, objectives=None, periodic: bool = False):
    """Build a ParsedRequirements with the given goal + optional
    periodic-incoming so the physics checker sees the right context."""
    from agentic_accelerator_design.models import PeriodicSolution

    incoming = (
        PeriodicSolution(particle="electron", energy_eV=1.0e9)
        if periodic
        else BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=5.0),
                twiss_y=TwissPlane(beta_m=5.0),
                emittance_x_normalized_m_rad=1e-6,
                emittance_y_normalized_m_rad=1e-6,
            )
        )
    )
    return ParsedRequirements(
        goal=goal,
        incoming=incoming,
        objectives=objectives or [],
        notes=NotesBundle(),
    )


def test_physics_check_flags_chromaticity_goal_without_dipole():
    """A goal that names chromaticity correction on a dipole-free lattice
    is a topology bug the LLM emitted — sextupole kicks scale with η_x
    which is zero everywhere without a bend. The check must catch it and
    tell the LLM to add a Dipole."""
    lattice = _lattice_from_kinds("quadrupole", "drift", "quadrupole")
    reqs = _reqs_with_goal("correct chromaticity to zero")
    violations = check_lattice_against_physics(lattice, reqs)
    assert len(violations) == 1
    assert "dispersion" in violations[0].lower()
    assert "no dipole" in violations[0].lower()
    assert "chromaticity" in violations[0].lower()


def test_physics_check_flags_r16_objective_without_dipole():
    """Same rule via a different keyword — momentum-resolution / R_16
    objectives also need dispersion, so require a Dipole."""
    lattice = _lattice_from_kinds("quadrupole", "quadrupole")
    reqs = _reqs_with_goal(
        "maximize momentum resolution at a spectrometer screen",
        objectives=["minimize |R_16| / sigma_x at the exit"],
    )
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("no dipole" in v.lower() for v in violations)


def test_physics_check_ignores_dispersion_free_goals():
    """Goals that don't require dispersion (Twiss matching, β minimization,
    plain beam transport) must NOT trip the check — false positives here
    poison the retry loop."""
    lattice = _lattice_from_kinds("quadrupole", "drift", "quadrupole")
    reqs = _reqs_with_goal("match beta_x to 3 m")
    assert check_lattice_against_physics(lattice, reqs) == []


def test_physics_check_flags_chicane_goal_with_too_few_dipoles():
    """A chicane / bunch-compression goal requires 4 dipoles; the checker
    must catch a design with fewer and tell the LLM the count."""
    lattice = _lattice_from_kinds(
        ("dipole", 0.01), "drift", ("dipole", -0.01)
    )  # only 2 dipoles
    reqs = _reqs_with_goal("compress the bunch with a chicane, target R_56 = 0.01 m")
    violations = check_lattice_against_physics(lattice, reqs)
    assert any(
        "chicane" in v.lower() and "4 dipoles" in v.lower()
        for v in violations
    )


def test_physics_check_flags_achromat_goal_with_no_dipoles():
    """Achromats need ≥2 dipoles arranged symmetrically; zero dipoles for
    an achromat request is a hard failure the LLM needs to fix."""
    lattice = _lattice_from_kinds("quadrupole", "drift", "quadrupole")
    reqs = _reqs_with_goal("design a double-bend achromat cell")
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("achromat" in v.lower() for v in violations)


def test_physics_check_flags_ring_goal_periodic_but_zero_dipoles():
    """A periodic request whose goal explicitly names a ring geometry MUST
    have dipoles or the geometry can't close. Zero dipoles → hard fail."""
    lattice = _lattice_from_kinds("quadrupole", "drift", "quadrupole")
    reqs = _reqs_with_goal(
        "design a 12-cell storage ring cell at 3 GeV", periodic=True
    )
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("ring" in v.lower() and "no dipoles" in v.lower() for v in violations)


def test_physics_check_flags_ring_goal_periodic_but_bend_sum_negligible():
    """A periodic ring lattice whose dipoles sum to essentially zero total
    bend (e.g. LLM emitted 1 dipole with angle 0.0001 rad) cannot close as
    a ring. Elegant's matched=1 would fail; catch it here."""
    lattice = _lattice_from_kinds(
        "quadrupole", ("dipole", 0.0001), "quadrupole"
    )
    reqs = _reqs_with_goal(
        "design a storage ring at 3 GeV", periodic=True
    )
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("2π/N" in v or "close" in v.lower() for v in violations)


def test_physics_check_lets_valid_ring_pass():
    """A ring lattice whose bend angles sum to a reasonable 2π/N must NOT
    trip the closure check. 4 dipoles of 0.5 rad each sum to 2 rad — well
    within a plausible N."""
    lattice = _lattice_from_kinds(
        ("dipole", 0.5), ("dipole", 0.5), ("dipole", 0.5), ("dipole", 0.5)
    )
    reqs = _reqs_with_goal(
        "design a 4-BA cell of a 3-cell storage ring", periodic=True
    )
    violations = check_lattice_against_physics(lattice, reqs)
    assert violations == []


def test_physics_check_periodic_transport_cell_without_ring_keyword_allowed():
    """A periodic request WITHOUT ring vocabulary in the goal (e.g. a
    repeating FODO matching cell that never has to close a ring) can
    legitimately have zero dipoles — the checker must not fire."""
    lattice = _lattice_from_kinds("quadrupole", "drift", "quadrupole", "drift")
    reqs = _reqs_with_goal(
        "design a repeating FODO transport cell for matched Twiss",
        periodic=True,
    )
    assert check_lattice_against_physics(lattice, reqs) == []


def test_extract_lattice_constraints_picks_up_exact_count_phrasings():
    assert extract_lattice_constraints(
        "Use exactly two quadrupoles in this matching section."
    ) == {
        "exact_counts": {"quadrupole": 2},
    }
    assert extract_lattice_constraints("3 dipoles arranged as a chicane.") == {
        "exact_counts": {"dipole": 3},
        "min_counts": {"dipole": 4},
    }
    assert extract_lattice_constraints(
        "EXACTLY 4 quads with thin drifts between them."
    ) == {
        "exact_counts": {"quadrupole": 4},
    }


def test_extract_lattice_constraints_picks_up_forbidden_kinds():
    out = extract_lattice_constraints("no sextupoles allowed in this section.")
    assert out == {"forbidden_kinds": ["sextupole"]}
    out = extract_lattice_constraints("Match without dipoles.")
    assert out == {"forbidden_kinds": ["dipole"]}


def test_extract_lattice_constraints_expands_named_topology_to_min_counts():
    assert extract_lattice_constraints("Use a quadrupole triplet for final focus.") == {
        "min_counts": {"quadrupole": 3},
    }
    assert extract_lattice_constraints("Doublet topology with a final drift.") == {
        "min_counts": {"quadrupole": 2},
    }


def test_extract_lattice_constraints_returns_empty_for_unconstrained_notes():
    assert extract_lattice_constraints("") == {}
    assert extract_lattice_constraints(None) == {}
    assert extract_lattice_constraints("1 GeV beam, round optics, 5 m of space.") == {}


# ---------------------------------------------------------------------------
# derive_lattice_constraints: the transformation from loose constraint strings
# + available_elements into the typed dict check_lattice_against_constraints
# consumes.
# ---------------------------------------------------------------------------


def _basic_reqs(**overrides) -> ParsedRequirements:
    """Minimum-viable new-shape ParsedRequirements for constraint-derivation
    tests. Overrides go straight into the ParsedRequirements constructor."""
    base = dict(
        goal="x",
        incoming=BeamDescription(
            beam=BeamInput(
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=5.0),
                twiss_y=TwissPlane(beta_m=5.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
    )
    base.update(overrides)
    return ParsedRequirements(**base)


def test_derive_lattice_constraints_extracts_from_each_constraint_string():
    """Each constraints[i] is regex-parsed independently and merged."""
    reqs = _basic_reqs(
        constraints=[
            "exactly 2 quadrupoles in the matching section",
            "no dipoles",
        ]
    )
    out = derive_lattice_constraints(reqs)
    assert out.get("exact_counts") == {"quadrupole": 2}
    assert out.get("forbidden_kinds") == ["dipole"]


def test_derive_lattice_constraints_merges_constraints_and_legacy_notes():
    """Legacy notes.lattice free text still contributes constraints during
    the migration window (removed with the legacy fields in commit 8)."""
    reqs = _basic_reqs(
        constraints=["no sextupoles"],
        notes=NotesBundle(lattice="use exactly two quadrupoles"),
    )
    out = derive_lattice_constraints(reqs)
    assert out["exact_counts"] == {"quadrupole": 2}
    assert out["forbidden_kinds"] == ["sextupole"]


def test_derive_lattice_constraints_normalizes_available_elements_to_kinds():
    """available_elements accepts loose kind names ('quads', 'bend') and
    canonicalizes them to the ``Element.kind`` discriminator values used by
    the checker."""
    reqs = _basic_reqs(available_elements=["quadrupole", "drift", "bend"])
    out = derive_lattice_constraints(reqs)
    assert out.get("allowed_kinds") == ["quadrupole", "drift", "dipole"]


def test_derive_lattice_constraints_skips_unrecognized_available_elements():
    """A junk entry in available_elements must not be treated as an allowed
    kind — otherwise the checker's set-difference logic would think every
    kind is allowed just because the list has one junk item."""
    reqs = _basic_reqs(available_elements=["quadrupole", "nonsense"])
    out = derive_lattice_constraints(reqs)
    assert out.get("allowed_kinds") == ["quadrupole"]


def test_derive_lattice_constraints_returns_empty_for_bare_request():
    """A request with no constraints and no available_elements yields no
    typed constraint dict — the planner is unrestricted."""
    reqs = _basic_reqs()
    assert derive_lattice_constraints(reqs) == {}


def test_check_lattice_against_constraints_rejects_kind_outside_allowed_set():
    """A lattice using a Dipole when only ``quadrupole`` is allowed must
    surface as a violation."""
    from agentic_accelerator_design.models import Dipole

    lattice = LatticeDesign(
        name="mixed",
        elements=[
            Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=1.0),
            Dipole(name="B1", length_m=1.0, bend_angle_rad=0.05),
        ],
    )
    violations = check_lattice_against_constraints(
        lattice, {"allowed_kinds": ["quadrupole"]}
    )
    assert len(violations) == 1
    assert "dipole" in violations[0]


def test_check_lattice_against_constraints_implicit_allows_drift_and_marker():
    """Drifts and markers are structural — sequencing quadrupoles requires
    drifts, so restricting available_elements to ``quadrupole`` alone must
    not forbid the drifts you need to space them."""
    from agentic_accelerator_design.models import Drift, Marker

    lattice = LatticeDesign(
        name="quads-with-drifts",
        elements=[
            Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=1.0),
            Drift(name="D1", length_m=0.5),
            Marker(name="M1"),
            Quadrupole(name="Q2", length_m=0.2, k1_1_per_m2=-1.0),
        ],
    )
    assert (
        check_lattice_against_constraints(lattice, {"allowed_kinds": ["quadrupole"]})
        == []
    )


def test_check_lattice_against_constraints_returns_empty_when_compliant():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=1.0),
            Quadrupole(name="Q2", length_m=0.2, k1_1_per_m2=-1.0),
        ],
    )
    constraints = {"exact_counts": {"quadrupole": 2}, "forbidden_kinds": ["dipole"]}
    assert check_lattice_against_constraints(lattice, constraints) == []


def test_check_lattice_against_constraints_catches_count_mismatch():
    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=1.0),
            Quadrupole(name="Q2", length_m=0.2, k1_1_per_m2=-1.0),
            Quadrupole(name="Q3", length_m=0.2, k1_1_per_m2=0.5),
        ],
    )
    violations = check_lattice_against_constraints(
        lattice, {"exact_counts": {"quadrupole": 2}}
    )
    assert len(violations) == 1
    assert "exactly 2" in violations[0]
    assert "has 3" in violations[0]


def test_check_lattice_against_constraints_catches_forbidden_kind():
    from agentic_accelerator_design.models import Dipole

    lattice = LatticeDesign(
        name="L",
        elements=[
            Quadrupole(name="Q1", length_m=0.2, k1_1_per_m2=1.0),
            Dipole(name="B1", length_m=1.0, bend_angle_rad=0.05),
        ],
    )
    violations = check_lattice_against_constraints(
        lattice, {"forbidden_kinds": ["dipole"]}
    )
    assert len(violations) == 1
    assert "dipole" in violations[0]


def test_design_lattice_with_constraint_retry_returns_first_design_when_compliant():
    requirements = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=2.0),
                twiss_y=TwissPlane(beta_m=2.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        constraints=["use exactly two quadrupoles"],
    )
    compliant_design = {
        "name": "doublet",
        "elements": [
            {"kind": "quadrupole", "name": "Q1", "length_m": 0.2, "k1_1_per_m2": 1.0},
            {"kind": "quadrupole", "name": "Q2", "length_m": 0.2, "k1_1_per_m2": -1.0},
        ],
    }
    call_count = {"n": 0}

    def fake_completion(**kwargs):
        call_count["n"] += 1
        return {"choices": [{"message": {"content": json.dumps(compliant_design)}}]}

    design, violations = design_lattice_with_constraint_retry(
        requirements, CONFIG, fake_completion
    )

    assert violations == []
    assert len(design.elements) == 2
    assert call_count["n"] == 1


def test_design_lattice_with_constraint_retry_re_calls_when_first_design_violates():
    requirements = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=2.0),
                twiss_y=TwissPlane(beta_m=2.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        constraints=["use exactly two quadrupoles"],
    )
    bad_design = {
        "name": "too_many",
        "elements": [
            {"kind": "quadrupole", "name": f"Q{i}", "length_m": 0.2, "k1_1_per_m2": 1.0}
            for i in range(4)
        ],
    }
    good_design = {
        "name": "doublet",
        "elements": [
            {"kind": "quadrupole", "name": "Q1", "length_m": 0.2, "k1_1_per_m2": 1.0},
            {"kind": "quadrupole", "name": "Q2", "length_m": 0.2, "k1_1_per_m2": -1.0},
        ],
    }
    call_count = {"n": 0}

    def fake_completion(**kwargs):
        call_count["n"] += 1
        payload = bad_design if call_count["n"] == 1 else good_design
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}

    design, violations = design_lattice_with_constraint_retry(
        requirements, CONFIG, fake_completion
    )

    assert violations == []
    assert len(design.elements) == 2
    assert call_count["n"] == 2


def test_design_lattice_with_constraint_retry_surfaces_unresolved_violations():
    requirements = ParsedRequirements(
        goal="x",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="electron",
                energy_eV=1.0e9,
                twiss_x=TwissPlane(beta_m=2.0),
                twiss_y=TwissPlane(beta_m=2.0),
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
            )
        ),
        objectives=["match beta_x = 3.0 m and beta_y = 3.0 m"],
        constraints=["use exactly two quadrupoles"],
    )
    bad_design = {
        "name": "too_many",
        "elements": [
            {"kind": "quadrupole", "name": f"Q{i}", "length_m": 0.2, "k1_1_per_m2": 1.0}
            for i in range(4)
        ],
    }

    def always_bad(**kwargs):
        return {"choices": [{"message": {"content": json.dumps(bad_design)}}]}

    design, violations = design_lattice_with_constraint_retry(
        requirements, CONFIG, always_bad, max_constraint_retries=2
    )

    assert design is not None
    assert violations


def test_extract_json_plain_text():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_json_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_bare_fences():
    assert _extract_json('```\n{"a": 1}\n```') == {"a": 1}


def test_design_lattice_retries_on_validation_error_then_succeeds():
    """A planner LLM that first emits an invalid Dipole (equal min/max bounds)
    and then a valid lattice on retry should succeed end-to-end rather than
    crashing the run."""
    invalid_then_valid = iter(
        [
            json.dumps(
                {
                    "name": "bad_dipole",
                    "elements": [
                        {
                            "kind": "dipole",
                            "name": "B1",
                            "length_m": 0.5,
                            "bend_angle_rad": 0.1,
                            "bend_angle_rad_min": 0.15707963,
                            "bend_angle_rad_max": 0.15707963,
                        }
                    ],
                }
            ),
            json.dumps(_valid_design()),
        ]
    )
    captured_prompts: list[str] = []

    def fake(**kwargs):
        captured_prompts.append(kwargs["messages"][-1]["content"])
        return {"choices": [{"message": {"content": next(invalid_then_valid)}}]}

    design, violations = design_lattice_with_constraint_retry(
        _requirements(), CONFIG, fake
    )

    assert design.name == "FODO cell"
    assert violations == []
    assert len(captured_prompts) == 2
    assert "schema validation" in captured_prompts[1]
    assert "min must be strictly less than max" in captured_prompts[1]


def test_design_lattice_raises_validation_error_after_budget_exhausted():
    """If the planner keeps emitting invalid JSON, we give up after the
    retry budget rather than looping forever."""
    bad = json.dumps(
        {
            "name": "bad",
            "elements": [
                {
                    "kind": "dipole",
                    "name": "B1",
                    "length_m": 0.5,
                    "bend_angle_rad": 0.1,
                    "bend_angle_rad_min": 0.15707963,
                    "bend_angle_rad_max": 0.15707963,
                }
            ],
        }
    )
    call_count = {"n": 0}

    def always_bad(**kwargs):
        call_count["n"] += 1
        return {"choices": [{"message": {"content": bad}}]}

    with pytest.raises(ValidationError):
        design_lattice_with_constraint_retry(_requirements(), CONFIG, always_bad)
    assert call_count["n"] == 3  # MAX_VALIDATION_RETRIES
