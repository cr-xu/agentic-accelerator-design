"""Tests for the new ObjectiveProgram surface (M2 chunk 2).

The typed-class evaluator is still in charge today; these tests exercise the
new machinery in isolation before the consumer swap.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_accelerator_design.models import (
    BeamDescription,
    BeamInput,
    Drift,
    LatticeDesign,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.objectives_transform import (
    ObjectiveProgram,
    compile_objective_program,
    run_objective_program,
    transform_objectives_regex_to_program,
)
from agentic_accelerator_design.optimization import (
    build_optimization_problem,
    evaluate_objectives,
)


def _requirements(objectives: list[str]) -> ParsedRequirements:
    return ParsedRequirements(
        goal="test goal",
        incoming=BeamDescription(
            beam=BeamInput(
                particle="proton",
                energy_eV=1.0e8,
                energy_spread=1.0e-4,
                emittance_x_normalized_m_rad=1.0e-6,
                emittance_y_normalized_m_rad=1.0e-6,
                twiss_x=TwissPlane(beta_m=1.0, alpha=0.0),
                twiss_y=TwissPlane(beta_m=1.0, alpha=0.0),
            )
        ),
        objectives=objectives,
    )


def _fake_sim_output(**outgoing) -> SimpleNamespace:
    """Minimal sim_output shape: sim_output.result.outgoing.<field>."""
    return SimpleNamespace(result=SimpleNamespace(outgoing=SimpleNamespace(**outgoing)))


def test_compile_extracts_objective_function():
    program = ObjectiveProgram(
        name="test",
        source="def objective(sim_output):\n    return {'x': 1.0}\n",
    )
    fn = compile_objective_program(program)
    assert callable(fn)
    assert fn(None) == {"x": 1.0}


def test_compile_rejects_source_without_objective_name():
    program = ObjectiveProgram(
        name="test", source="def other(sim_output):\n    return {}\n"
    )
    with pytest.raises(ValueError, match="objective"):
        compile_objective_program(program)


def test_compile_propagates_syntax_error():
    program = ObjectiveProgram(name="test", source="def objective(:\n    pass\n")
    with pytest.raises(SyntaxError):
        compile_objective_program(program)


def test_run_returns_dict_on_happy_path():
    fn = lambda _: {"loss": 3.14}
    assert run_objective_program(fn, None) == {"loss": 3.14}


def test_run_returns_none_when_function_raises():
    def boom(_):
        raise RuntimeError("simulation blew up")

    assert run_objective_program(boom, None) is None


def test_run_returns_none_on_non_dict_return():
    assert run_objective_program(lambda _: 3.14, None) is None
    assert run_objective_program(lambda _: [1, 2, 3], None) is None


def test_run_returns_none_on_non_string_key():
    assert run_objective_program(lambda _: {1: 2.0}, None) is None


def test_run_returns_none_on_non_numeric_value():
    assert run_objective_program(lambda _: {"loss": "not a number"}, None) is None


def test_run_returns_none_on_non_finite_value():
    assert run_objective_program(lambda _: {"loss": float("inf")}, None) is None
    assert run_objective_program(lambda _: {"loss": float("nan")}, None) is None


def test_regex_to_program_emits_beta_match_source():
    program = transform_objectives_regex_to_program(
        _requirements(["match beta_x = 3.0 and beta_y = 5.0"])
    )
    assert program.name == "regex_fallback"
    assert "beta_x_match" in program.source
    assert "beta_y_match" in program.source
    fn = compile_objective_program(program)
    # Perfect match → zero residual.
    losses = run_objective_program(
        fn, _fake_sim_output(beta_x_m=3.0, beta_y_m=5.0, alpha_x=0.0, alpha_y=0.0)
    )
    assert losses == {"beta_x_match": 0.0, "beta_y_match": 0.0}


def test_regex_to_program_emits_normalized_squared_residual():
    program = transform_objectives_regex_to_program(
        _requirements(["match beta_x = 3.0"])
    )
    fn = compile_objective_program(program)
    # 3.6 is 20% high → normalized squared residual = (0.2)² = 0.04.
    losses = run_objective_program(
        fn, _fake_sim_output(beta_x_m=3.6, beta_y_m=0.0, alpha_x=0.0, alpha_y=0.0)
    )
    assert losses is not None
    assert losses["beta_x_match"] == pytest.approx(0.04)


def test_regex_to_program_falls_back_to_final_beta_when_nothing_recognized():
    program = transform_objectives_regex_to_program(_requirements([]))
    assert "final_beta_x" in program.source
    assert "final_beta_y" in program.source
    fn = compile_objective_program(program)
    losses = run_objective_program(
        fn, _fake_sim_output(beta_x_m=2.5, beta_y_m=1.5, alpha_x=0.0, alpha_y=0.0)
    )
    assert losses == {"final_beta_x": 2.5, "final_beta_y": 1.5}


def test_regex_to_program_records_untranslated_chromaticity_in_rationale():
    program = transform_objectives_regex_to_program(
        _requirements(["correct chromaticity"])
    )
    assert "chromaticity" in program.rationale.lower()


def test_regex_to_program_records_free_text_in_rationale():
    program = transform_objectives_regex_to_program(
        _requirements(["maximize momentum resolution at the screen"])
    )
    # Free-text objective isn't scorable via regex → rationale explains,
    # source falls back to minimize final β.
    assert "free-text" in program.rationale.lower() or "resolution" in program.rationale
    fn = compile_objective_program(program)
    losses = run_objective_program(
        fn, _fake_sim_output(beta_x_m=1.0, beta_y_m=1.0, alpha_x=0.0, alpha_y=0.0)
    )
    assert losses == {"final_beta_x": 1.0, "final_beta_y": 1.0}


# --- Equivalence tests: prove the new regex-to-program path produces the
# same residual dict today's typed-class evaluate_objectives does, for the
# standard cases. Chromaticity paths intentionally diverge (documented).


def _two_quad_lattice() -> LatticeDesign:
    return LatticeDesign(
        name="two-quad",
        elements=[
            Drift(name="D1", length_m=0.5),
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=3.0),
            Drift(name="D2", length_m=0.5),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-3.0),
        ],
    )


def _twiss(
    beta_x: float, beta_y: float, alpha_x: float = 0.0, alpha_y: float = 0.0
) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta_x,
        alpha_x=alpha_x,
        beta_y_m=beta_y,
        alpha_y=alpha_y,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e8,
    )


def _equivalence_pair(
    objective_text: str, outgoing: TwissPoint
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Run both the typed-class evaluator and the ObjectiveProgram path on
    the same requirements + simulation result. Returns (old, new)."""
    reqs = _requirements([objective_text])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = SimulationResult(
        status="ok",
        incoming=outgoing,
        outgoing=outgoing,
        per_element=[outgoing],
        total_length_m=1.0,
    )
    old = evaluate_objectives(result, problem, reqs)
    program = transform_objectives_regex_to_program(reqs)
    fn = compile_objective_program(program)
    new = run_objective_program(fn, _fake_sim_output(**outgoing.model_dump()))
    return old, new


def test_regex_program_matches_evaluator_on_beta_target_zero_residual():
    old, new = _equivalence_pair(
        "match beta_x = 3.0 m and beta_y = 5.0 m", _twiss(3.0, 5.0)
    )
    assert new == old


def test_regex_program_matches_evaluator_on_beta_target_nonzero_residual():
    old, new = _equivalence_pair(
        "match beta_x = 4.0 m and beta_y = 10.0 m", _twiss(2.0, 5.0)
    )
    assert new == old  # both dicts == {"beta_x_match": 0.25, "beta_y_match": 0.25}


def test_regex_program_matches_evaluator_on_alpha_terms():
    old, new = _equivalence_pair(
        "match beta_x = 1.0 m, alpha_x = 0.0, alpha_y = 2.0",
        _twiss(1.0, 5.0, alpha_x=1.0, alpha_y=0.0),
    )
    assert new == old


def test_regex_program_matches_evaluator_on_minimize_final_beta_default():
    # No target → both paths inject MinimizeFinalBeta and emit {final_beta_x, final_beta_y}.
    old, new = _equivalence_pair("", _twiss(3.5, 4.5))
    assert new == old
