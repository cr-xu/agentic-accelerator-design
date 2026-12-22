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


def test_design_lattice_retry_prompt_carries_physics_snapshot_when_populated():
    """A2c: outer-loop redesign retries populate observables-agnostic
    physics-snapshot fields on RetryAttempt (residuals, observables,
    loss trace, rationale) so the planner LLM sees the failing
    lattice's actual optimizer output — not just the judge's
    compressed critique. Residuals + observables are rendered as
    key=value dumps so ANY LLM-defined residual name and ANY
    backend-populated observable surface directly, no hardcoded
    field list. The renderer emits a 'Physics snapshot:' block ONLY
    when at least one field is populated — sparse-eval retries
    (built before any optimization) get NO physics block."""
    prior_with_physics = RetryAttempt(
        attempt_index=1,
        lattice=LatticeDesign(
            name="failed FODO",
            elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0)],
        ),
        sim_status="ok",
        verdict_reason=("chromaticity target missed and η_x=0 everywhere — no dipole"),
        verdict_confidence="high",
        best_loss=2.569,
        initial_loss=2.573,
        loss_trace_sample=[2.573, 2.571, 2.570, 2.569, 2.569, 2.569],
        # A custom LLM-defined residual name (not one of the canonical
        # 'beta_x_match' / 'chrom_x_match' ones) — proves the renderer
        # surfaces whatever the ObjectiveProgram chose to score, no
        # hardcoded key list.
        residuals={"momentum_resolution": -0.042, "chrom_x_match": 0.17},
        # Adaptive observables — Twiss exit fields plus a ring scalar
        # (chromaticity_x from run.tuned_chromaticity) plus a custom
        # metric a future execution might add. Renderer walks whatever's
        # there.
        observables={
            "beta_x [m]": 3.14,
            "alpha_x": 0.02,
            "dispersion_x [m]": 0.0,
            "chromaticity_x": -1.7,
        },
        objective_program_rationale=(
            "chromaticity residual normalized by 0.1 floor; returns None "
            "when chrom.well_defined is False"
        ),
    )
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(
        _requirements(), CONFIG, fake_completion, prior_attempts=[prior_with_physics]
    )
    user_msg = captured["messages"][1]["content"]
    # Physics snapshot block present + every populated field surfaces
    # in the rendered prompt so the LLM can reason about them.
    assert "Physics snapshot:" in user_msg
    assert "Loss: initial=2.573" in user_msg
    assert "best=2.569" in user_msg
    assert "Loss trace (downsampled)" in user_msg
    # Custom residual name surfaces directly — no hardcoded key list.
    assert "momentum_resolution=-0.042" in user_msg
    assert "chrom_x_match=0.17" in user_msg
    # Adaptive observables — including a ring scalar that came from
    # tuned_chromaticity, not from SimulationResult.outgoing.
    assert "beta_x [m]=3.14" in user_msg
    assert "chromaticity_x=-1.7" in user_msg
    assert "Optimizer was scoring: chromaticity residual" in user_msg
    # And the redesign-instructing sentence references the snapshot so
    # the LLM knows it should USE that data, not just the judge's line.
    assert "reason about WHY the optimizer landed there" in user_msg


def test_design_lattice_retry_prompt_omits_physics_block_when_snapshot_empty():
    """Backward-compat: sparse-eval retries build a RetryAttempt with
    no physics fields populated (there was no optimization yet to
    snapshot). The renderer must emit NO physics block for such an
    attempt, keeping the retry prompt byte-identical to pre-A2c
    output for that path."""
    prior_no_physics = RetryAttempt(
        attempt_index=1,
        lattice=LatticeDesign(
            name="failed FODO",
            elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0)],
        ),
        sim_status="ok",
        verdict_reason="Simulation converged but the sparse-eval judge rejected it.",
        verdict_confidence="medium",
    )
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design_lattice(
        _requirements(), CONFIG, fake_completion, prior_attempts=[prior_no_physics]
    )
    user_msg = captured["messages"][1]["content"]
    assert "PRIOR ATTEMPTS THAT FAILED" in user_msg
    assert "Attempt 1" in user_msg
    # No physics block since nothing was populated.
    assert "Physics snapshot:" not in user_msg
    assert "Loss:" not in user_msg
    assert "Tuned-lattice observables:" not in user_msg


def _attempt_with_snapshot(
    i: int,
    best_loss: float,
    residuals: dict[str, float] | None = None,
    observables: dict[str, float] | None = None,
) -> RetryAttempt:
    return RetryAttempt(
        attempt_index=i,
        sim_status="ok",
        lattice=LatticeDesign(
            name=f"attempt{i}",
            elements=[Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.0)],
        ),
        verdict_reason=f"attempt {i} failure reason",
        best_loss=best_loss,
        initial_loss=2.5,
        residuals=residuals,
        observables=observables,
    )


def test_retry_prompt_renders_cross_attempt_comparison_with_multiple_snapshots():
    """A2d: with ≥2 snapshotted prior attempts, the retry prompt gets a
    CROSS-ATTEMPT COMPARISON block showing best_loss + per-residual +
    per-observable trajectories, with a ✓best marker on the winning
    entry per row. Lets the planner LLM see 'residual X improved 3→2→1
    → keep pushing that direction' vs 'residual Y plateaued at
    5.7→5.7→5.7 → try a different topology family'."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    attempts = [
        _attempt_with_snapshot(
            1,
            best_loss=2.5,
            residuals={"chrom_x_match": 6.25, "beta_x_match": 0.1},
            observables={"beta_x [m]": 3.0, "chromaticity_x": -1.7},
        ),
        _attempt_with_snapshot(
            2,
            best_loss=1.8,
            residuals={"chrom_x_match": 3.24, "beta_x_match": 0.2},
            observables={"beta_x [m]": 4.2, "chromaticity_x": -1.4},
        ),
        _attempt_with_snapshot(
            3,
            best_loss=0.9,
            residuals={"chrom_x_match": 0.81, "beta_x_match": 0.3},
            observables={"beta_x [m]": 5.1, "chromaticity_x": -1.1},
        ),
    ]
    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=attempts)
    user_msg = captured["messages"][1]["content"]

    assert "CROSS-ATTEMPT COMPARISON" in user_msg
    # best_loss trajectory + ✓best on the winner (attempt 3, lowest).
    assert "best_loss: [2.5, 1.8, 0.9 ✓best]" in user_msg
    # Residual trajectories with ✓best on the direction that improved.
    assert "residual[chrom_x_match]: [6.25, 3.24, 0.81 ✓best]" in user_msg
    # residual[beta_x_match] got WORSE across attempts — ✓best on
    # attempt 1 since the framework is minimizing residuals.
    assert "residual[beta_x_match]: [0.1 ✓best, 0.2, 0.3]" in user_msg
    # Observables show the trajectory but NO ✓best marker — "best" for
    # an observable is goal-dependent.
    assert "observable[beta_x [m]]: [3, 4.2, 5.1]" in user_msg
    assert "✓best" not in _extract_observable_lines(
        user_msg
    ), "observable rows shouldn't carry the ✓best marker"
    # The instruction sentence tells the LLM to READ the diff.
    assert (
        "CROSS-ATTEMPT COMPARISON block is\nprompt" not in user_msg
    )  # sanity: block name preserved
    assert "if a residual improved across attempts" in user_msg


def _extract_observable_lines(prompt: str) -> str:
    return "\n".join(line for line in prompt.splitlines() if "observable[" in line)


def test_retry_prompt_omits_cross_attempt_diff_when_only_one_snapshot():
    """Single snapshot → no trajectory to draw; the CROSS-ATTEMPT
    COMPARISON block is omitted. Keeps the retry prompt token-cheap
    on the first redesign iteration."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    attempts = [
        _attempt_with_snapshot(1, best_loss=2.5, residuals={"chrom_x_match": 6.25}),
    ]
    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=attempts)
    user_msg = captured["messages"][1]["content"]
    assert "Physics snapshot:" in user_msg  # per-attempt block still fires
    assert "CROSS-ATTEMPT COMPARISON (trajectory" not in user_msg


def test_retry_prompt_omits_cross_attempt_diff_when_no_attempts_have_snapshots():
    """Mix of sparse-eval retries (no physics fields populated) with
    just one plain attempt: no diff renders. Guards against emitting a
    single-row 'comparison' that isn't actually a comparison."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    plain = RetryAttempt(
        attempt_index=1,
        lattice=LatticeDesign(
            name="plain",
            elements=[Quadrupole(name="QF", length_m=0.3, k1_1_per_m2=2.0)],
        ),
        sim_status="ok",
        verdict_reason="sparse-eval retry, no physics recorded",
        verdict_confidence="medium",
    )
    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=[plain])
    user_msg = captured["messages"][1]["content"]
    assert "CROSS-ATTEMPT COMPARISON (trajectory" not in user_msg


def test_retry_prompt_cross_attempt_diff_skips_keys_only_present_in_one_attempt():
    """A residual key that shows up in exactly ONE snapshot (e.g., the
    LLM redesigned mid-run and its new ObjectiveProgram returned a
    different residual set) is skipped from the diff — one datapoint
    isn't a trajectory. The multi-attempt key still appears."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    attempts = [
        _attempt_with_snapshot(
            1,
            best_loss=2.5,
            residuals={"shared_key": 1.0, "only_in_attempt_1": 42.0},
        ),
        _attempt_with_snapshot(
            2,
            best_loss=1.8,
            residuals={"shared_key": 0.5, "only_in_attempt_2": 99.0},
        ),
    ]
    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=attempts)
    user_msg = captured["messages"][1]["content"]
    # The cross-attempt comparison row for shared_key must be present.
    assert "residual[shared_key]:" in user_msg
    # single-attempt keys don't get a comparison row — but each still
    # appears in its own per-attempt Physics snapshot block. So we
    # assert on the ROW form (residual[key]:) not the raw key.
    assert "residual[only_in_attempt_1]" not in user_msg
    assert "residual[only_in_attempt_2]" not in user_msg


def test_retry_prompt_cross_attempt_diff_renders_na_for_missing_values():
    """When an attempt's residual dict lacks a key another attempt has,
    the missing cell reads 'n/a' rather than skipping the whole row.
    This is different from "key only in one attempt" (which is
    skipped entirely) — here the key appears in ≥2 attempts, so the
    row renders, with n/a for the attempts that didn't populate."""
    captured: dict = {}

    def fake_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    attempts = [
        _attempt_with_snapshot(
            1, best_loss=2.5, residuals={"key_a": 1.0, "key_b": 5.0}
        ),
        _attempt_with_snapshot(2, best_loss=1.8, residuals={"key_a": 0.5}),
        _attempt_with_snapshot(
            3, best_loss=0.9, residuals={"key_a": 0.1, "key_b": 3.0}
        ),
    ]
    design_lattice(_requirements(), CONFIG, fake_completion, prior_attempts=attempts)
    user_msg = captured["messages"][1]["content"]
    # key_b renders across attempts even though attempt 2 didn't populate it.
    assert "residual[key_b]: [5, n/a, 3 ✓best]" in user_msg


# ---------------------------------------------------------------------------
# A1: physics-informed topology guidance + periodic-mode branch
# ---------------------------------------------------------------------------


def test_transport_observable_does_not_force_topology_retry():
    req = _requirements().model_copy(
        update={
            "goal": "Measure R56",
            "constraints": [],
            "notes": NotesBundle(),
            "available_elements": [],
        }
    )
    calls = []

    def propose(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(_valid_design())}}]}

    design, violations = design_lattice_with_constraint_retry(req, CONFIG, propose)
    assert violations == []
    assert len(calls) == 1
    assert all(el.kind != "dipole" for el in design.elements)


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
            elements.append(Quadrupole(name=name, length_m=0.3, k1_1_per_m2=1.0))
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
    assert any("chicane" in v.lower() and "4 dipoles" in v.lower() for v in violations)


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
    reqs = _reqs_with_goal("design a 12-cell storage ring cell at 3 GeV", periodic=True)
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("ring" in v.lower() and "no dipoles" in v.lower() for v in violations)


def test_physics_check_flags_ring_goal_periodic_but_bend_sum_negligible():
    """A periodic ring lattice whose dipoles sum to essentially zero total
    bend (e.g. LLM emitted 1 dipole with angle 0.0001 rad) cannot close as
    a ring. Elegant's matched=1 would fail; catch it here."""
    lattice = _lattice_from_kinds("quadrupole", ("dipole", 0.0001), "quadrupole")
    reqs = _reqs_with_goal("design a storage ring at 3 GeV", periodic=True)
    violations = check_lattice_against_physics(lattice, reqs)
    assert any("2π/N" in v or "close" in v.lower() for v in violations)


def test_physics_check_lets_valid_ring_pass():
    """A ring lattice whose bend angles sum to a reasonable 2π/N must NOT
    trip the closure check. 4 dipoles of 0.5 rad each sum to 2 rad — well
    within a plausible N."""
    lattice = _lattice_from_kinds(
        ("dipole", 0.5), ("dipole", 0.5), ("dipole", 0.5), ("dipole", 0.5)
    )
    reqs = _reqs_with_goal("design a 4-BA cell of a 3-cell storage ring", periodic=True)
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
    }
    assert extract_lattice_constraints(
        "EXACTLY 4 quads with thin drifts between them."
    ) == {
        "exact_counts": {"quadrupole": 4},
    }


def test_explicit_count_ranges_allow_interior_counts():
    constraints = derive_lattice_constraints(
        _basic_reqs(
            constraints=["at least one quadrupole", "at most three quadrupoles"]
        )
    )
    assert constraints == {
        "min_counts": {"quadrupole": 1},
        "max_counts": {"quadrupole": 3},
    }
    assert not check_lattice_against_constraints(
        _lattice_from_kinds("quadrupole", "quadrupole"), constraints
    )
    assert check_lattice_against_constraints(_lattice_from_kinds("drift"), constraints)
    assert check_lattice_against_constraints(
        _lattice_from_kinds(*["quadrupole"] * 4), constraints
    )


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
    reqs = _basic_reqs(
        available_elements=[
            "quadrupole",
            "drift",
            "bend",
            "transverse deflecting cavities",
        ]
    )
    out = derive_lattice_constraints(reqs)
    assert out.get("allowed_kinds") == [
        "quadrupole",
        "drift",
        "dipole",
        "transverse_deflecting_cavity",
    ]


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
