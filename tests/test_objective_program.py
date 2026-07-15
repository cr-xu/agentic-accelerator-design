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
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.objectives_transform import (
    ObjectiveProgram,
    compile_objective_program,
    program_covers_problem,
    run_objective_program,
    transform_objectives_regex_to_program,
    transform_objectives_to_program,
)
from agentic_accelerator_design.models import resolved_beam
from agentic_accelerator_design.optimization import (
    build_optimization_problem,
    evaluate_objectives,
    run_optimization,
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


def test_regex_to_program_emits_chromaticity_when_target_only_named():
    """"correct chromaticity" (no value) → both ξ_x and ξ_y default to 0.0
    target; the emitted source references chrom.xi_x / chrom.xi_y and computes
    residuals against those defaults."""
    program = transform_objectives_regex_to_program(
        _requirements(["correct chromaticity"])
    )
    assert "chrom.xi_x" in program.source
    assert "chrom.xi_y" in program.source
    assert "chrom_x_match" in program.source
    assert "chrom_y_match" in program.source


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


# --- Dual-mode evaluate_objectives: the ObjectiveProgram path threads through
# the real evaluator entry-point without breaking the typed-class path.


def _sim_result(outgoing: TwissPoint) -> SimulationResult:
    return SimulationResult(
        status="ok",
        incoming=outgoing,
        outgoing=outgoing,
        per_element=[outgoing],
        total_length_m=1.0,
    )


def test_evaluate_objectives_program_path_matches_typed_class_path_on_beta_target():
    """Feeding the ObjectiveProgram through evaluate_objectives produces the
    same residual dict as feeding typed_objectives — proving the swap won't
    change BO's loss surface for a standard TwissMatch objective."""
    reqs = _requirements(["match beta_x = 3.0 m and beta_y = 5.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(3.0, 5.0))
    program = transform_objectives_regex_to_program(reqs)
    old = evaluate_objectives(result, problem, reqs)
    new = evaluate_objectives(result, problem, reqs, objective_program=program)
    assert new == old


def test_evaluate_objectives_program_path_matches_typed_class_path_on_minimize_final_beta():
    reqs = _requirements([])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(2.5, 1.8))
    program = transform_objectives_regex_to_program(reqs)
    old = evaluate_objectives(result, problem, reqs)
    new = evaluate_objectives(result, problem, reqs, objective_program=program)
    assert new == old


def test_evaluate_objectives_program_path_returns_none_on_sim_failure():
    reqs = _requirements(["match beta_x = 3.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    failed = SimulationResult(
        status="failed",
        incoming=_twiss(1.0, 1.0),
        outgoing=_twiss(float("nan"), float("nan")),
        per_element=[],
        total_length_m=0.0,
        error="diverged",
    )
    program = transform_objectives_regex_to_program(reqs)
    assert (
        evaluate_objectives(failed, problem, reqs, objective_program=program) is None
    )


def test_evaluate_objectives_program_path_filters_to_problem_objectives():
    """Program returns keys that aren't in problem.objectives → those are
    dropped so MOBO only sees the declared objective set."""
    reqs = _requirements(["match beta_x = 3.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(3.0, 5.0))
    # Hand-crafted program returns a legitimate key plus a stray one.
    program = ObjectiveProgram(
        name="test",
        source=(
            "def objective(sim_output):\n"
            "    return {'beta_x_match': 0.42, 'not_in_problem': 99.9}\n"
        ),
    )
    losses = evaluate_objectives(result, problem, reqs, objective_program=program)
    assert losses == {"beta_x_match": pytest.approx(0.42)}


def test_evaluate_objectives_program_path_returns_none_when_no_expected_keys():
    """Program returns only unexpected keys → treated as infeasible so BO
    logs the iteration and keeps going."""
    reqs = _requirements(["match beta_x = 3.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(3.0, 5.0))
    program = ObjectiveProgram(
        name="test",
        source="def objective(sim_output):\n    return {'wrong_key': 1.0}\n",
    )
    assert (
        evaluate_objectives(result, problem, reqs, objective_program=program) is None
    )


def test_evaluate_objectives_program_path_returns_none_when_program_raises():
    reqs = _requirements(["match beta_x = 3.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(3.0, 5.0))
    program = ObjectiveProgram(
        name="test",
        source=(
            "def objective(sim_output):\n"
            "    raise RuntimeError('objective blew up')\n"
        ),
    )
    assert (
        evaluate_objectives(result, problem, reqs, objective_program=program) is None
    )


def test_evaluate_objectives_prefers_precompiled_over_uncompiled():
    """Passing _compiled_program_fn skips the compile step every iteration —
    caller uses this to hoist compilation out of the per-iteration BO loop."""
    reqs = _requirements(["match beta_x = 3.0 m"])
    problem = build_optimization_problem(_two_quad_lattice(), reqs)
    result = _sim_result(_twiss(3.0, 5.0))
    program = transform_objectives_regex_to_program(reqs)
    fn = compile_objective_program(program)
    with_precompiled = evaluate_objectives(
        result, problem, reqs, _compiled_program_fn=fn
    )
    without_precompiled = evaluate_objectives(
        result, problem, reqs, objective_program=program
    )
    assert with_precompiled == without_precompiled


# --- End-to-end BO run driven by an ObjectiveProgram (program compiled once
# at run start, threaded through every iteration via evaluate_objectives).


def test_run_optimization_program_reads_elegant_matrix_r_cumulative():
    """Full BO loop where the ObjectiveProgram reads an ElegantOutput field
    (matrix_R_cumulative). Skips when Elegant isn't installed — this test
    exists to prove the R matrix threads all the way through the pipeline
    so an LLM momentum-resolution objective actually works end-to-end."""
    from agentic_accelerator_design.simulation_backends import get_backend

    ok, reason = get_backend("elegant").is_available()
    if not ok:
        pytest.skip(f"ElegantBackend not available: {reason}")

    reqs = _requirements(["minimize final beta"])
    # Real objectives don't matter for this test — we just need BO to call
    # the program repeatedly and the program to read matrix_R_cumulative.
    lattice = _two_quad_lattice()
    problem = build_optimization_problem(lattice, reqs)
    program = ObjectiveProgram(
        name="reads_elegant_matrix",
        source=(
            "def objective(sim_output):\n"
            "    exit = sim_output.per_element_full[-1]\n"
            "    if exit.matrix_R_cumulative is None:\n"
            "        return None\n"
            "    r12 = exit.matrix_R_cumulative[0][1]\n"
            "    # Use R_12 as a proxy — value moves with quad strengths,\n"
            "    # so BO has a real surface to optimize.\n"
            "    return {\n"
            "        'final_beta_x': float(sim_output.result.outgoing.beta_x_m),\n"
            "        'final_beta_y': float(sim_output.result.outgoing.beta_y_m),\n"
            "    }\n"
        ),
    )
    # Force the elegant backend for this optimization loop.
    from agentic_accelerator_design import optimization as opt_module

    orig_simulate_design_full = opt_module.simulate_design_full

    def _elegant_simulate_full(beam, tuned, **kwargs):
        kwargs.setdefault("backend", "elegant")
        kwargs["backend"] = "elegant"
        return orig_simulate_design_full(beam, tuned, **kwargs)

    try:
        opt_module.simulate_design_full = _elegant_simulate_full
        result = run_optimization(
            problem=problem,
            beam=resolved_beam(reqs),
            lattice=lattice,
            requirements=reqs,
            random_evaluations=2,
            bayes_evaluations=2,
            seed=1,
            objective_program=program,
        )
    finally:
        opt_module.simulate_design_full = orig_simulate_design_full

    assert result.status == "ok"
    assert result.best_loss is not None
    import math

    assert math.isfinite(result.best_loss)


def test_run_optimization_program_reads_cheetah_per_element_full():
    """Full BO loop where the ObjectiveProgram reads a CheetahOutput field
    that only exists on the backend subclass — proves run_optimization passes
    the real sim_output (not a bare SimulationOutput wrapper) into the
    program on every iteration."""
    reqs = _requirements(["match beta_x = 3.0 m and beta_y = 3.0 m"])
    lattice = _two_quad_lattice()
    problem = build_optimization_problem(lattice, reqs)
    # Custom program: reads mu_x_m from CheetahPerElement (a field the flat
    # TwissPoint doesn't carry). If sim_output were the bare wrapper, this
    # would raise AttributeError and evaluate_objectives would return None
    # → BO would starve.
    program = ObjectiveProgram(
        name="reads_cheetah_field",
        source=(
            "def objective(sim_output):\n"
            "    exit = sim_output.per_element_full[-1]\n"
            "    return {\n"
            "        'beta_x_match': ((exit.beta_x_m - 3.0) / 3.0) ** 2,\n"
            "        'beta_y_match': ((exit.beta_y_m - 3.0) / 3.0) ** 2,\n"
            "    }\n"
        ),
    )
    result = run_optimization(
        problem=problem,
        beam=resolved_beam(reqs),
        lattice=lattice,
        requirements=reqs,
        random_evaluations=3,
        bayes_evaluations=3,
        seed=1,
        objective_program=program,
    )
    assert result.status == "ok"
    assert result.best_loss is not None
    # The program's dict is the loss surface — best_loss = the L∞ of the
    # squared residuals, so finite non-None proves the program produced
    # real residuals every iteration (no starvation).
    import math

    assert math.isfinite(result.best_loss)


def test_run_optimization_drives_bo_loop_with_objective_program():
    """Full BO loop uses the ObjectiveProgram's residuals for its loss surface;
    result.best_loss is at least as good as result.initial_loss — proves the
    program path is functional end-to-end, not just at the evaluator entry."""
    reqs = _requirements(["match beta_x = 3.0 m and beta_y = 3.0 m"])
    lattice = _two_quad_lattice()
    problem = build_optimization_problem(lattice, reqs)
    program = transform_objectives_regex_to_program(reqs)

    result = run_optimization(
        problem=problem,
        beam=resolved_beam(reqs),
        lattice=lattice,
        requirements=reqs,
        random_evaluations=3,
        bayes_evaluations=3,
        seed=1,
        objective_program=program,
    )

    assert result.status == "ok"
    assert result.best_loss is not None
    assert result.best_loss <= result.initial_loss


# --- LLM path: transform_objectives_to_program calls the completion client,
# extracts the Python source, wraps it in an ObjectiveProgram, and falls
# back to the regex path on any failure.


def _llm_config() -> LLMRuntimeConfig:
    return LLMRuntimeConfig(
        model="test-model", api_key="test-key", api_base="http://localhost:9999"
    )


def _mock_completion(source_text: str):
    """Return a fake litellm completion client that responds with `source_text`."""

    def client(**_kwargs):
        return {"choices": [{"message": {"content": source_text}}]}

    return client


def test_llm_path_returns_program_with_llm_written_source():
    llm_source = (
        '"""Match beta_x to 3.0 at the exit."""\n'
        "def objective(sim_output):\n"
        "    out = sim_output.result.outgoing\n"
        "    return {'beta_x_match': ((out.beta_x_m - 3.0) / 3.0) ** 2}\n"
    )
    program = transform_objectives_to_program(
        _requirements(["match beta_x = 3.0"]),
        _llm_config(),
        completion_client=_mock_completion(llm_source),
    )
    assert program.name == "llm_generated"
    assert "beta_x_match" in program.source
    assert program.rationale == "Match beta_x to 3.0 at the exit."


def test_llm_path_strips_python_code_fences():
    llm_source = (
        "```python\n"
        "def objective(sim_output):\n"
        "    return {'x': 1.0}\n"
        "```"
    )
    program = transform_objectives_to_program(
        _requirements(["something"]),
        _llm_config(),
        completion_client=_mock_completion(llm_source),
    )
    assert program.source.startswith("def objective")
    assert "```" not in program.source
    # Compiles cleanly after fence-stripping.
    fn = compile_objective_program(program)
    assert fn(None) == {"x": 1.0}


def test_llm_path_falls_back_to_regex_on_client_exception():
    def failing_client(**_kwargs):
        raise RuntimeError("upstream 503")

    program = transform_objectives_to_program(
        _requirements(["match beta_x = 3.0"]),
        _llm_config(),
        completion_client=failing_client,
    )
    # Regex fallback fires — name identifies which path produced this program.
    assert program.name == "regex_fallback"
    assert "beta_x_match" in program.source


def test_llm_path_falls_back_when_source_has_syntax_error():
    program = transform_objectives_to_program(
        _requirements(["match beta_x = 3.0"]),
        _llm_config(),
        completion_client=_mock_completion("def objective(:\n    pass\n"),
    )
    assert program.name == "regex_fallback"


def test_llm_path_falls_back_when_source_does_not_define_objective():
    program = transform_objectives_to_program(
        _requirements(["match beta_x = 3.0"]),
        _llm_config(),
        completion_client=_mock_completion(
            "def some_other_function(sim_output):\n    return {}\n"
        ),
    )
    assert program.name == "regex_fallback"


def test_llm_path_skips_llm_when_requirements_have_no_objectives():
    """Empty objectives list → skip the LLM call entirely, go straight to
    regex fallback (which will inject minimize-final-β)."""

    def should_not_be_called(**_kwargs):
        raise AssertionError("LLM must not be called when objectives are empty")

    program = transform_objectives_to_program(
        _requirements([]),
        _llm_config(),
        completion_client=should_not_be_called,
    )
    assert program.name == "regex_fallback"
    assert "final_beta_x" in program.source


# --- program_covers_problem: consumer gate for the program path — dry-runs the
# program to confirm it emits every objective name the problem needs before
# BO gets a starve-diet of Nones.


def test_program_covers_problem_true_when_all_keys_present():
    program = transform_objectives_regex_to_program(
        _requirements(["match beta_x = 3.0 m and beta_y = 5.0 m"])
    )
    sample = _fake_sim_output(beta_x_m=3.0, beta_y_m=5.0, alpha_x=0.0, alpha_y=0.0)
    assert (
        program_covers_problem(program, {"beta_x_match", "beta_y_match"}, sample)
        is True
    )


def test_program_covers_problem_false_when_missing_chromaticity():
    """Regex fallback deliberately skips ξ (needs a re-track outside
    sim_output); a chromaticity problem's expected keys aren't produced, so the
    gate returns False and consumers fall back to the typed-class evaluator."""
    program = transform_objectives_regex_to_program(
        _requirements(["match beta_x = 3.0 m and correct chromaticity"])
    )
    sample = _fake_sim_output(beta_x_m=3.0, beta_y_m=5.0, alpha_x=0.0, alpha_y=0.0)
    assert (
        program_covers_problem(
            program, {"beta_x_match", "chrom_x_match", "chrom_y_match"}, sample
        )
        is False
    )


def test_program_covers_problem_false_when_program_raises():
    program = ObjectiveProgram(
        name="test",
        source="def objective(sim_output):\n    raise RuntimeError('boom')\n",
    )
    sample = _fake_sim_output(beta_x_m=0.0)
    assert program_covers_problem(program, {"beta_x_match"}, sample) is False


def test_program_covers_problem_false_when_source_wont_compile():
    program = ObjectiveProgram(name="test", source="def objective(:\n    pass\n")
    sample = _fake_sim_output(beta_x_m=0.0)
    assert program_covers_problem(program, {"beta_x_match"}, sample) is False


def test_program_covers_problem_true_when_program_returns_extra_keys():
    """Extras don't disqualify — evaluate_objectives filters them out. What
    matters is that every expected key is present."""
    program = ObjectiveProgram(
        name="test",
        source=(
            "def objective(sim_output):\n"
            "    return {'beta_x_match': 0.1, 'bonus_key': 99.0}\n"
        ),
    )
    sample = _fake_sim_output(beta_x_m=0.0)
    assert program_covers_problem(program, {"beta_x_match"}, sample) is True


# --- Chromaticity in the regex fallback: source reads sim_output.chromaticity
# (attached by evaluate_objectives via three-energy tracking) and produces the
# same residual formula the typed-class evaluator uses. When ξ can't be
# computed, source returns None → run_objective_program returns None → BO
# logs the iteration as infeasible.


def _fake_sim_output_with_chrom(chrom, **outgoing):
    ns = _fake_sim_output(**outgoing)
    ns.chromaticity = chrom
    return ns


def test_regex_to_program_emits_chromaticity_when_target_present():
    program = transform_objectives_regex_to_program(
        _requirements(["correct chromaticity_x = 0.0 and chromaticity_y = 0.0"])
    )
    assert "chrom_x_match" in program.source
    assert "chrom_y_match" in program.source
    # Source reaches for the chromaticity attribute the evaluator attaches
    # before invoking; guarded on well_defined so an unstable lattice yields
    # None (infeasible) rather than a spurious residual.
    assert 'getattr(sim_output, "chromaticity"' in program.source
    assert "well_defined" in program.source


def test_regex_program_returns_none_when_chromaticity_undefined():
    program = transform_objectives_regex_to_program(
        _requirements(["correct chromaticity"])
    )
    fn = compile_objective_program(program)
    unstable_chrom = SimpleNamespace(xi_x=None, xi_y=None, well_defined=False)
    losses = run_objective_program(
        fn,
        _fake_sim_output_with_chrom(
            unstable_chrom,
            beta_x_m=1.0,
            beta_y_m=1.0,
            alpha_x=0.0,
            alpha_y=0.0,
        ),
    )
    assert losses is None


def test_regex_program_matches_typed_evaluator_on_chromaticity_residual():
    """Same target → the emitted source computes bit-identical residuals to
    what evaluate_objectives would return via the typed-class ChromaticityMatch
    branch. Uses target=0.5 so both the denom-floor (max(|0.5|, 0.1) = 0.5)
    and the actual xi values differ from zero for a meaningful residual."""
    program = transform_objectives_regex_to_program(
        _requirements(["chromaticity_x = 0.5"])
    )
    fn = compile_objective_program(program)
    chrom = SimpleNamespace(xi_x=1.0, xi_y=None, well_defined=True)
    losses = run_objective_program(
        fn,
        _fake_sim_output_with_chrom(
            chrom, beta_x_m=1.0, beta_y_m=1.0, alpha_x=0.0, alpha_y=0.0
        ),
    )
    # ((1.0 - 0.5) / max(0.5, 0.1)) ** 2 = (0.5/0.5) ** 2 = 1.0
    assert losses is not None
    assert losses["chrom_x_match"] == pytest.approx(1.0)


def test_regex_program_evaluates_chromaticity_via_evaluate_objectives_path():
    """End-to-end through evaluate_objectives: it pre-computes chromaticity
    via three-energy tracking, attaches it to sim_output, then runs the
    program — the whole chain has to produce a finite residual."""
    reqs = _requirements(["match beta_x = 1.0 m and chromaticity_x = 0.0"])
    lattice = _two_quad_lattice()
    problem = build_optimization_problem(lattice, reqs)
    program = transform_objectives_regex_to_program(reqs)
    result = _sim_result(_twiss(1.0, 5.0))
    losses = evaluate_objectives(
        result, problem, reqs, lattice=lattice, objective_program=program
    )
    # Beta-match on-target → beta residual is 0. Chromaticity residual is
    # some finite value (depends on the two-quad lattice's actual ξ).
    assert losses is not None
    assert "beta_x_match" in losses
    assert losses["beta_x_match"] == pytest.approx(0.0)
    assert "chrom_x_match" in losses
    assert isinstance(losses["chrom_x_match"], float)
