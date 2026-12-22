"""Unit tests for the keyword→Python-source template library.

These tests lock the invariants the pre-refactor typed-class path enforced
implicitly (through :func:`transform_objectives_regex_to_program`) — every
residual formula, every default, every dedup rule. A change in a residual
number here would silently shift what BO scores on every existing β/α/ξ run,
which is exactly the class of drift this refactor is trying to eliminate.

The tests here do not exercise :func:`render_objective_program` (that arrives
in commit B) — they exercise the templates module in isolation so a template
regression is caught before it can propagate through the pipeline.
"""

from __future__ import annotations

import pytest

from agentic_accelerator_design.objectives_templates import (
    ALPHA_X_MATCH,
    ALPHA_Y_MATCH,
    BETA_X_MATCH,
    BETA_Y_MATCH,
    CHROM_X_MATCH,
    CHROM_Y_MATCH,
    CHROMATICITY_KEYS,
    FINAL_BETA_KEYS,
    LABEL_BY_KEY,
    SCORABLE_MATCH_KEYS,
    TARGETED_TEMPLATES,
    UNIT_BY_KEY,
    assemble_final_beta_fallback,
    assemble_from_matches,
    element_kind_for_objective,
    match_templates,
)

# ---------------------------------------------------------------------------
# match_templates — regex coverage of the vocabulary
# ---------------------------------------------------------------------------


def test_match_templates_matches_beta_x_with_equals_and_metres():
    matches = match_templates(["match beta_x = 3 m"])
    assert len(matches) == 1
    assert matches[0].template is BETA_X_MATCH
    assert matches[0].target == pytest.approx(3.0)
    assert matches[0].source_index == 0


def test_match_templates_matches_beta_x_with_unicode_and_arrow():
    matches = match_templates(["β_x → 2.5 m"])
    assert len(matches) == 1
    assert matches[0].template is BETA_X_MATCH
    assert matches[0].target == pytest.approx(2.5)


def test_match_templates_matches_both_beta_planes_on_one_string():
    matches = match_templates(["match beta_x = 3 m and beta_y = 4 m"])
    tags = [(m.template.residual_key, m.target) for m in matches]
    assert ("beta_x_match", 3.0) in tags
    assert ("beta_y_match", 4.0) in tags


def test_match_templates_scientific_notation_roundtrip():
    """Regression: pre-widening ``[\\d.]+`` captured only the mantissa on
    ``1e-05``, silently planting the wrong target in the compiled objective.
    """
    matches = match_templates(["match beta_x = 1e-5 m"])
    assert len(matches) == 1
    assert matches[0].target == pytest.approx(1e-5)


def test_match_templates_alpha_target_zero():
    matches = match_templates(["alpha_x = 0"])
    assert len(matches) == 1
    assert matches[0].template is ALPHA_X_MATCH
    assert matches[0].target == pytest.approx(0.0)


def test_match_templates_chromaticity_targeted_single_plane():
    matches = match_templates(["correct chromaticity_x = 0.5"])
    # Targeted chromaticity match ONLY — the bare-token fallback must not
    # add a chrom_y=0.0 companion when the user only asked for x.
    assert [(m.template.residual_key, m.target) for m in matches] == [
        ("chrom_x_match", 0.5)
    ]


def test_match_templates_chromaticity_bare_token_expands_to_both_planes():
    matches = match_templates(["correct chromaticity"])
    tags = [(m.template.residual_key, m.target) for m in matches]
    assert ("chrom_x_match", 0.0) in tags
    assert ("chrom_y_match", 0.0) in tags


def test_match_templates_empty_input_returns_empty():
    assert match_templates([]) == []


def test_match_templates_prose_only_returns_empty():
    """The load-bearing negative: prose that isn't in the template vocabulary
    returns [] so the caller routes to the LLM path (commit B) or refuses."""
    assert match_templates(["maximize momentum resolution at YAGBEND"]) == []


def test_match_templates_preserves_source_index_across_multiple_strings():
    matches = match_templates(
        ["beta_x = 3", "alpha_y = 0.5"],
    )
    assert len(matches) == 2
    assert matches[0].source_index == 0
    assert matches[0].template is BETA_X_MATCH
    assert matches[1].source_index == 1
    assert matches[1].template is ALPHA_Y_MATCH


# ---------------------------------------------------------------------------
# element_kind_for_objective — orchestrator variable-scoping lookup
# ---------------------------------------------------------------------------


def test_element_kind_for_objective_beta_is_quadrupole():
    assert element_kind_for_objective("match beta_x = 3") == "quadrupole"


def test_element_kind_for_objective_chromaticity_targeted_is_sextupole():
    assert element_kind_for_objective("chromaticity_x = 0.5") == "sextupole"


def test_element_kind_for_objective_chromaticity_bare_token_is_sextupole():
    assert element_kind_for_objective("correct chromaticity") == "sextupole"


def test_element_kind_for_objective_prose_is_none():
    assert element_kind_for_objective("keep the beam through") is None


# ---------------------------------------------------------------------------
# assemble_from_matches — source-string invariants
# ---------------------------------------------------------------------------


def test_assemble_beta_x_source_is_normalized_squared_residual():
    """Preserve the exact residual formula: ((out.beta_x_m - T) / T) ** 2.

    This locks the ``((a-T)/T)**2`` form; a switch to ``((a-T)/max(abs(T), ε))**2``
    would change residual magnitudes for the T~1e-6 corner and break every
    existing benchmark. If a divide-by-zero on T=0 becomes a problem, add a
    validator at the parser layer — do not silently change the formula here.
    """
    matches = match_templates(["match beta_x = 3.0 m"])
    program = assemble_from_matches(matches, rationale="test")
    assert (
        'losses["beta_x_match"] = ((out.beta_x_m - 3.0) / 3.0) ** 2' in program.source
    )
    assert program.expected_keys == ["beta_x_match"]
    assert program.expected_targets == {"beta_x_match": 3.0}


def test_assemble_alpha_x_source_is_absolute_squared_residual():
    """α residual is absolute (not normalized) so a target of 0 doesn't
    divide-by-zero. Locks the ``(out.alpha_x - T) ** 2`` form."""
    matches = match_templates(["alpha_x = 0"])
    program = assemble_from_matches(matches, rationale="test")
    assert 'losses["alpha_x_match"] = (out.alpha_x - 0.0) ** 2' in program.source


def test_assemble_chromaticity_wraps_in_guard_and_floors_divisor():
    """Chromaticity residual: guard first, then the per-plane residual with
    ``max(abs(T), 0.1)`` divisor floor."""
    matches = match_templates(["chromaticity_x = 0.5"])
    program = assemble_from_matches(matches, rationale="test")
    assert 'chrom = getattr(sim_output, "chromaticity", None)' in program.source
    assert "if chrom is None or not chrom.well_defined:" in program.source
    assert "        return None" in program.source
    assert "if chrom.xi_x is not None:" in program.source
    assert (
        'losses["chrom_x_match"] = ((chrom.xi_x - 0.5) / max(abs(0.5), 0.1)) ** 2'
        in program.source
    )


def test_assemble_chromaticity_guard_emitted_once_when_both_planes_match():
    """Bare-token chromaticity → both planes; guard block must appear exactly
    once, not once per plane."""
    matches = match_templates(["correct chromaticity"])
    program = assemble_from_matches(matches, rationale="test")
    assert (
        program.source.count('chrom = getattr(sim_output, "chromaticity", None)') == 1
    )
    assert program.source.count("if chrom is None or not chrom.well_defined:") == 1
    # Both plane residual lines present
    assert 'losses["chrom_x_match"]' in program.source
    assert 'losses["chrom_y_match"]' in program.source


def test_assemble_deduplicates_repeated_residual_key():
    """If the user typed ``beta_x = 3`` twice, the residual is emitted once
    (first target wins). Prevents duplicate losses-dict keys from silently
    getting the later value in Python's dict-write semantics."""
    matches = match_templates(["beta_x = 3 and beta_x = 4"])
    program = assemble_from_matches(matches, rationale="test")
    # Only one beta_x_match residual line (with target 3, the first match)
    assert program.source.count('losses["beta_x_match"]') == 1
    assert "3.0" in program.source
    # If dedup failed, the second target 4 would have overwritten
    assert program.expected_targets == {"beta_x_match": 3.0}


def test_assemble_composite_beta_x_and_beta_y_no_key_collision():
    matches = match_templates(["beta_x = 3 and beta_y = 4"])
    program = assemble_from_matches(matches, rationale="test")
    assert program.expected_keys == ["beta_x_match", "beta_y_match"]
    assert program.expected_targets == {"beta_x_match": 3.0, "beta_y_match": 4.0}
    assert (
        'losses["beta_x_match"] = ((out.beta_x_m - 3.0) / 3.0) ** 2' in program.source
    )
    assert (
        'losses["beta_y_match"] = ((out.beta_y_m - 4.0) / 4.0) ** 2' in program.source
    )


def test_assemble_scientific_notation_target_renders_as_python_float():
    matches = match_templates(["beta_x = 1e-5"])
    program = assemble_from_matches(matches, rationale="test")
    # Python's repr of 1e-5 is "1e-05" — check the residual carries the
    # small target, not the truncated mantissa "1".
    assert "1e-05" in program.source
    assert "1e-05) ** 2" in program.source


def test_assemble_empty_matches_raises():
    """Empty match list is a caller bug — use assemble_final_beta_fallback
    when you've decided the default fallback is warranted, don't sneak an
    empty list past this function."""
    with pytest.raises(ValueError, match="requires at least one TemplateMatch"):
        assemble_from_matches([], rationale="test")


def test_assemble_final_beta_fallback_source_and_keys():
    program = assemble_final_beta_fallback(
        rationale="no objectives declared; minimizing final β"
    )
    assert 'losses["final_beta_x"] = float(out.beta_x_m)' in program.source
    assert 'losses["final_beta_y"] = float(out.beta_y_m)' in program.source
    assert program.expected_keys == ["final_beta_x", "final_beta_y"]
    assert program.expected_targets == {}


def test_assembled_source_docstring_escapes_triple_quotes():
    """Rationale strings that contain ``\"\"\"`` (e.g. an LLM's docstring
    quoted verbatim) would break the outer docstring; escape them."""
    program = assemble_final_beta_fallback(rationale='has """ triple quotes')
    # The generated docstring should compile — no unterminated string literal.
    compile(program.source, "<test>", "exec")


def test_assembled_source_compiles():
    """Every source path this module emits must be valid Python. Sanity check
    across a representative selection of the template shapes."""
    for input_str in [
        "beta_x = 3",
        "beta_y = 4",
        "alpha_x = 0",
        "alpha_y = 0.5",
        "chromaticity_x = 0.5",
        "correct chromaticity",
        "beta_x = 3 and chromaticity",
    ]:
        matches = match_templates([input_str])
        program = assemble_from_matches(matches, rationale=f"test: {input_str}")
        compile(program.source, "<test>", "exec")
    fallback = assemble_final_beta_fallback(rationale="test")
    compile(fallback.source, "<test>", "exec")


# ---------------------------------------------------------------------------
# LABEL_BY_KEY / UNIT_BY_KEY — reporter integration
# ---------------------------------------------------------------------------


def test_label_and_unit_dicts_cover_every_residual_key():
    """Every residual key any template can emit must have a label AND a unit
    entry (units may be None for dimensionless quantities). If a template is
    added without updating these dicts the reporter will crash on that key."""
    for tmpl in TARGETED_TEMPLATES:
        assert tmpl.residual_key in LABEL_BY_KEY, tmpl.residual_key
        assert tmpl.residual_key in UNIT_BY_KEY, tmpl.residual_key
    for key in FINAL_BETA_KEYS:
        assert key in LABEL_BY_KEY
        assert key in UNIT_BY_KEY


def test_scorable_and_chromaticity_keysets_agree_with_templates():
    """The frozensets consumers import must match what the templates emit —
    a drift here would silently make the quality gate think a residual isn't
    scorable, or make chromaticity detection miss."""
    assert CHROMATICITY_KEYS == frozenset(
        {CHROM_X_MATCH.residual_key, CHROM_Y_MATCH.residual_key}
    )
    assert SCORABLE_MATCH_KEYS == frozenset(t.residual_key for t in TARGETED_TEMPLATES)


# ---------------------------------------------------------------------------
# Runtime behavior: compile the emitted source and run it against a stub sim
# output — locks the residual VALUE (not just the source string).
# ---------------------------------------------------------------------------


def _compile_source(source: str):
    ns: dict = {}
    exec(compile(source, "<test>", "exec"), ns)
    return ns["objective"]


class _StubOutgoing:
    def __init__(self, beta_x_m=0.0, beta_y_m=0.0, alpha_x=0.0, alpha_y=0.0):
        self.beta_x_m = beta_x_m
        self.beta_y_m = beta_y_m
        self.alpha_x = alpha_x
        self.alpha_y = alpha_y


class _StubResult:
    def __init__(self, outgoing):
        self.outgoing = outgoing


class _StubChromaticity:
    def __init__(self, xi_x=None, xi_y=None, well_defined=True):
        self.xi_x = xi_x
        self.xi_y = xi_y
        self.well_defined = well_defined


class _StubSimOutput:
    def __init__(self, outgoing, chromaticity=None):
        self.result = _StubResult(outgoing)
        self.chromaticity = chromaticity


def test_runtime_beta_x_match_zero_at_target():
    matches = match_templates(["beta_x = 3"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing(beta_x_m=3.0))
    assert fn(sim) == {"beta_x_match": 0.0}


def test_runtime_beta_x_match_normalized_squared():
    matches = match_templates(["beta_x = 3"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing(beta_x_m=3.6))
    # ((3.6 - 3) / 3)**2 == 0.04
    assert fn(sim)["beta_x_match"] == pytest.approx(0.04)


def test_runtime_alpha_x_match_absolute_squared():
    matches = match_templates(["alpha_x = 0"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing(alpha_x=0.3))
    # (0.3 - 0)**2 == 0.09
    assert fn(sim)["alpha_x_match"] == pytest.approx(0.09)


def test_runtime_chromaticity_match_with_floor():
    matches = match_templates(["chromaticity_x = 0.5"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing(), chromaticity=_StubChromaticity(xi_x=1.0))
    # ((1.0 - 0.5) / max(abs(0.5), 0.1))**2 == (0.5/0.5)**2 == 1.0
    assert fn(sim)["chrom_x_match"] == pytest.approx(1.0)


def test_runtime_chromaticity_returns_none_when_lattice_unstable():
    matches = match_templates(["correct chromaticity"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(
        _StubOutgoing(),
        chromaticity=_StubChromaticity(xi_x=1.0, xi_y=1.0, well_defined=False),
    )
    assert fn(sim) is None


def test_runtime_chromaticity_returns_none_when_chromaticity_missing():
    matches = match_templates(["correct chromaticity"])
    fn = _compile_source(assemble_from_matches(matches, rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing())  # chromaticity=None
    assert fn(sim) is None


def test_runtime_final_beta_fallback_reads_outgoing_beta():
    fn = _compile_source(assemble_final_beta_fallback(rationale="t").source)
    sim = _StubSimOutput(_StubOutgoing(beta_x_m=1.5, beta_y_m=2.5))
    assert fn(sim) == {"final_beta_x": 1.5, "final_beta_y": 2.5}
