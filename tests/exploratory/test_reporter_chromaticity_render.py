"""Exploratory tests for how the reporter describes chromaticity targets/results.

The "report" the user sees is produced by an LLM. What this module owns
deterministically is the prompt fed to that LLM via ``_build_v2_prompt`` (and,
through ``generate_report``, the user-message in the chat payload). The tests
below probe that prompt: when chromaticity is in play, the description must
appear; when it isn't, it must stay out; mode label must be preserved; and a
not-well-defined chromaticity must degrade gracefully instead of leaking NaN.
"""

import json

from agentic_accelerator_design.chromaticity import Chromaticity
from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.models import (
    BeamInput,
    LatticeDesign,
    NotesBundle,
    OptimizationResult,
    ParsedRequirements,
    Quadrupole,
    SimulationResult,
    TargetTwiss,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.reporter import _build_v2_prompt, generate_report


def _twiss_point(beta: float = 10.0) -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=beta,
        alpha_x=0.0,
        beta_y_m=beta,
        alpha_y=0.0,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e9,
    )


def _requirements(
    *,
    chrom_target: bool = False,
    topology: str = "transport",
) -> ParsedRequirements:
    target = TargetTwiss(beta_x_m=3.0, beta_y_m=3.0)
    if chrom_target:
        target = TargetTwiss(
            beta_x_m=3.0,
            beta_y_m=3.0,
            chromaticity_x=0.0,
            chromaticity_y=0.0,
        )
    return ParsedRequirements(
        summary="match beta with chromaticity correction",
        beam=BeamInput(
            particle="electron",
            energy_eV=1.0e9,
            twiss_x=TwissPlane(beta_m=10.0),
            twiss_y=TwissPlane(beta_m=10.0),
            emittance_x_normalized_m_rad=1.0e-6,
            emittance_y_normalized_m_rad=1.0e-6,
        ),
        target=target,
        notes=NotesBundle(),
        lattice_topology=topology,
    )


def _lattice() -> LatticeDesign:
    return LatticeDesign(
        name="L",
        elements=[Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.0)],
    )


def _sim() -> SimulationResult:
    pt = _twiss_point()
    return SimulationResult(
        status="ok",
        incoming=pt,
        outgoing=pt,
        per_element=[pt],
        total_length_m=0.2,
    )


def _opt() -> OptimizationResult:
    return OptimizationResult(
        status="ok",
        initial_loss=10.0,
        best_loss=0.5,
        best_params={"QF.k1_1_per_m2": 1.5},
        iterations=[],
        total_iterations=10,
    )


def _config() -> LLMRuntimeConfig:
    return LLMRuntimeConfig(
        model="p/m",
        provider=None,
        api_key="k",
        api_base="https://x/v1",
    )


def _capturing_fake():
    captured: dict = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return {
            "choices": [
                {"message": {"content": json.dumps({"name": "x", "report": "y"})}}
            ]
        }

    return fake, captured


def test_chromaticity_present_mentions_xi_or_chromaticity_in_prompt():
    # Pin the function-controlled contribution: render with and without a
    # Chromaticity object and assert the difference comes from the reporter's
    # chromaticity-rendering branch (not from the Requirements JSON dump,
    # which contains the field names "chromaticity_x"/"chromaticity_y" either
    # way).
    reqs = _requirements(chrom_target=True, topology="ring")
    s1 = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, None)
    chrom = Chromaticity(xi_x=-0.7, xi_y=-0.4, mode="ring", well_defined=True)
    s2 = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, chrom)
    assert (
        "ξ" in s2
    ), f"rendered prompt with chromaticity present should mention ξ; got: {s2!r}"
    assert "ξ" not in s1, (
        "rendered prompt without a Chromaticity object should not mention ξ; "
        f"got: {s1!r}"
    )
    assert s2.lower().count("chromaticity") > s1.lower().count("chromaticity"), (
        "reporter's chromaticity-rendering branch should add more 'chromaticity' "
        f"mentions than the Requirements dump alone; s1={s1!r} s2={s2!r}"
    )


def test_no_chromaticity_argument_keeps_chromaticity_out_of_prompt_body():
    # Requirements have no chromaticity target and no Chromaticity object is
    # passed in: the reporter body should not invent the word.
    reqs = _requirements(chrom_target=False, topology="transport")
    prompt = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, None)
    # The Requirements JSON dump includes the chromaticity_x / chromaticity_y
    # field NAMES (they're declared on TargetTwiss as None). The reporter's
    # own narrative body — appended after the structured dumps — is what we
    # check here. Split on the structured dump boundary.
    after_dumps = prompt.split("Initial simulation status", 1)[1]
    lower = after_dumps.lower()
    assert "chromaticity" not in lower, (
        "reporter should not introduce 'chromaticity' narrative when no "
        f"Chromaticity object is provided; tail of prompt was: {after_dumps!r}"
    )
    assert "ξ" not in after_dumps


def test_ring_mode_label_is_preserved_in_prompt():
    """Mirror the transport-mode test exactly: pin 'ring' inside the isolated
    chromaticity line, not the broader prompt where it would also appear in the
    Requirements JSON dump and trivially satisfy `'ring' in prompt`."""
    reqs = _requirements(chrom_target=True, topology="ring")
    chrom = Chromaticity(xi_x=-0.5, xi_y=-0.3, mode="ring", well_defined=True)
    prompt = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, chrom)
    chrom_line = prompt.split("Chromaticity", 1)[1].split("\n", 1)[0]
    assert (
        "ring" in chrom_line
    ), f"expected 'ring' in chromaticity line, got: {chrom_line!r}"
    assert "transport" not in chrom_line


def test_transport_mode_label_is_preserved_in_prompt():
    reqs = _requirements(chrom_target=False, topology="transport")
    chrom = Chromaticity(xi_x=-0.2, xi_y=-0.1, mode="transport", well_defined=True)
    prompt = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, chrom)
    chrom_line = prompt.split("Chromaticity", 1)[1].split("\n", 1)[0]
    assert (
        "transport" in chrom_line
    ), f"expected 'transport' in chromaticity line, got: {chrom_line!r}"
    assert "ring" not in chrom_line


def test_well_defined_false_renders_graceful_note_not_nan():
    reqs = _requirements(chrom_target=True, topology="ring")
    bad = Chromaticity(xi_x=None, xi_y=None, mode="ring", well_defined=False)
    prompt = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, bad)
    lower = prompt.lower()
    # Must mark unwell explicitly so the LLM doesn't fabricate a number.
    assert (
        ("undefined" in lower)
        or ("not well-defined" in lower)
        or ("could not compute" in lower)
        or ("unstable" in lower)
    ), f"expected a graceful undefined/unstable note, got: {prompt!r}"
    # Must NOT leak Python's None or NaN into the chromaticity narrative.
    chrom_line = prompt.split("Chromaticity", 1)[1].split("\n\n", 1)[0]
    assert "nan" not in chrom_line.lower()
    assert "None" not in chrom_line


def test_xi_x_and_xi_y_both_render_numerically_when_present():
    reqs = _requirements(chrom_target=True, topology="ring")
    chrom = Chromaticity(xi_x=-1.234, xi_y=0.567, mode="ring", well_defined=True)
    prompt = _build_v2_prompt(reqs, _lattice(), _sim(), _opt(), _sim(), None, chrom)
    # The reporter uses %+.3g formatting, so check the leading digits of each.
    assert "-1.23" in prompt, f"missing xi_x value in prompt: {prompt!r}"
    assert (
        "0.567" in prompt or "+0.567" in prompt
    ), f"missing xi_y value in prompt: {prompt!r}"
    # Both axis labels must appear so the reader can attribute the numbers.
    assert "ξ_x" in prompt and "ξ_y" in prompt


def test_generate_report_forwards_chromaticity_to_llm_user_message():
    # End-to-end: an LLM client capturing its messages should see the same
    # ξ description that _build_v2_prompt produces.
    reqs = _requirements(chrom_target=True, topology="ring")
    fake, captured = _capturing_fake()
    chrom = Chromaticity(xi_x=-0.42, xi_y=-0.31, mode="ring", well_defined=True)
    generate_report(
        reqs, _lattice(), _sim(), _opt(), _sim(), _config(), fake, chromaticity=chrom
    )
    user_msg = captured["messages"][1]["content"]
    assert "Chromaticity" in user_msg
    assert "ring" in user_msg
    assert "-0.42" in user_msg
    assert "-0.31" in user_msg
