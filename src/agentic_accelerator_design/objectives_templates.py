"""Deterministic keyword→Python-source templates for common BO objectives.

The user's directive: keyword-matchable objectives (β/α/ξ + numeric target) get
a Python source template composed inline, no LLM round-trip. Everything else
(free-form prose, element-scoped goals, constraints) falls through to the LLM
path in :func:`objectives_transform.render_objective_program`. Templates ARE
source strings, not typed classes.

The seven templates below are byte-for-byte compatible with the residual
formulas the old typed-class path emitted (see the pre-refactor
``transform_objectives_regex_to_program``): normalized squared error for β
targets, absolute squared error for α targets, chromaticity residual with a
0.1 floor on the divisor. That compatibility is locked by regression tests in
``tests/test_objectives_templates.py`` — a formula change here would silently
shift the residuals of every existing β/α/ξ run, which is exactly the class of
drift this refactor is trying to eliminate elsewhere.

This module is import-safe from anywhere: it depends only on ``re`` and
:class:`typing.NamedTuple`. It does NOT import
:class:`objectives_transform.ObjectiveProgram` to keep the templates → transform
direction one-way.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# Shared numeric literal: signed integers/decimals plus scientific notation
# (``1e-5``, ``2.5E+7``). Lifted verbatim from the pre-refactor
# ``objectives_transform._NUMBER_VALUE`` — the widening from ``[\d.]+`` to this
# form was a real bug fix (mantissa-only capture silently truncated sci-notation
# targets), preserved here.
_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"


class ObjectiveTemplate(NamedTuple):
    """One keyword→source snippet the matcher can recognize.

    ``regex`` is a case-insensitive compiled pattern with a ``target`` named
    group holding the numeric value the user typed. ``residual_key`` is the
    canonical BO loss key this template emits — the reporter, quality gate,
    and orchestrator all look this key up in :data:`LABEL_BY_KEY` /
    :data:`UNIT_BY_KEY`. ``element_kind`` is the lattice element kind whose
    strengths this residual is sensitive to (used by the orchestrator to scope
    per-stage variable subsets); ``None`` for a template whose scoring
    surface isn't cleanly tied to a single element kind.

    ``source_line`` is a Python source line (already indented to fit inside
    a ``def objective(sim_output):`` body) that reads a field on
    ``sim_output`` and writes into a local ``losses`` dict. It uses named
    ``{target}`` placeholders resolved via ``.format(target=<value>)`` —
    ``!r`` is used on the placeholder so a target of ``3.0`` renders as
    ``3.0`` (float repr), preserving sci-notation round-trip.
    """

    regex: re.Pattern[str]
    residual_key: str
    element_kind: str | None
    source_line: str


# Targeted templates — each requires a numeric target in the user's text.
# Order is the order matches appear in the assembled program when multiple
# templates fire on the same objective string.

BETA_X_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:β|beta)[_\s]*x\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="beta_x_match",
    element_kind="quadrupole",
    source_line=(
        '    losses["beta_x_match"] = ((out.beta_x_m - {target!r}) / {target!r}) ** 2'
    ),
)

BETA_Y_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:β|beta)[_\s]*y\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="beta_y_match",
    element_kind="quadrupole",
    source_line=(
        '    losses["beta_y_match"] = ((out.beta_y_m - {target!r}) / {target!r}) ** 2'
    ),
)

ALPHA_X_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:α|alpha)[_\s]*x\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="alpha_x_match",
    element_kind="quadrupole",
    # NOT normalized — α targets are frequently 0 and would divide-by-zero;
    # absolute squared error is what the pre-refactor code emitted.
    source_line='    losses["alpha_x_match"] = (out.alpha_x - {target!r}) ** 2',
)

ALPHA_Y_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:α|alpha)[_\s]*y\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="alpha_y_match",
    element_kind="quadrupole",
    source_line='    losses["alpha_y_match"] = (out.alpha_y - {target!r}) ** 2',
)

CHROM_X_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:ξ|xi|chromaticity)[_\s]*x\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="chrom_x_match",
    element_kind="sextupole",
    # Two-line block: guard on ``chrom.xi_x is not None`` (only-one-plane
    # requested case) before scoring. Divisor is ``max(abs(T), 0.1)`` so a
    # target of 0 doesn't blow up.
    source_line=(
        "    if chrom.xi_x is not None:\n"
        '        losses["chrom_x_match"] = '
        "((chrom.xi_x - {target!r}) / max(abs({target!r}), 0.1)) ** 2"
    ),
)

CHROM_Y_MATCH = ObjectiveTemplate(
    regex=re.compile(
        rf"(?:ξ|xi|chromaticity)[_\s]*y\s*(?:=|:|to|of|is|→|->)\s*(?P<target>{_NUMBER})",
        re.IGNORECASE,
    ),
    residual_key="chrom_y_match",
    element_kind="sextupole",
    source_line=(
        "    if chrom.xi_y is not None:\n"
        '        losses["chrom_y_match"] = '
        "((chrom.xi_y - {target!r}) / max(abs({target!r}), 0.1)) ** 2"
    ),
)

TARGETED_TEMPLATES: tuple[ObjectiveTemplate, ...] = (
    BETA_X_MATCH,
    BETA_Y_MATCH,
    ALPHA_X_MATCH,
    ALPHA_Y_MATCH,
    CHROM_X_MATCH,
    CHROM_Y_MATCH,
)

# Bare chromaticity token — "correct chromaticity" with no target defaults
# both planes to 0. Only fires when NO targeted chromaticity match on the
# same objective string.
_CHROM_TOKEN = re.compile(r"chromaticit(?:y|ies)", re.IGNORECASE)


class TemplateMatch(NamedTuple):
    """A single (template, target) hit against one objective string.

    ``source_index`` is the index into the original ``list[str]`` — the
    orchestrator uses it to preserve per-stage assignment when
    :func:`match_templates` returns multiple hits from one input.
    """

    source_index: int
    template: ObjectiveTemplate
    target: float


def match_templates(objectives: list[str]) -> list[TemplateMatch]:
    """Regex-scan each objective string for template hits, in source order.

    Returns one :class:`TemplateMatch` per (string × template × capture).
    Bare-token chromaticity ("correct chromaticity" with no plane target)
    expands to two matches (χ_x=0.0, χ_y=0.0) but only when NEITHER plane
    was targeted on the same string — preserving the pre-refactor
    ``_parse_objective_text`` behavior at
    ``objectives_transform._parse_objective_text``.

    An empty return value means no template matched anywhere in
    ``objectives``. The caller (in ``objectives_transform``) decides what to
    do next: route to the LLM path when free-text is the user's intent, or
    apply the ``final_beta`` fallback when the LLM is unavailable AND the
    input was empty. This module never chooses the fallback itself.
    """
    matches: list[TemplateMatch] = []
    for i, text in enumerate(objectives):
        chrom_targeted_this_string = False
        for tmpl in TARGETED_TEMPLATES:
            for m in tmpl.regex.finditer(text):
                target = float(m.group("target"))
                matches.append(
                    TemplateMatch(source_index=i, template=tmpl, target=target)
                )
                if tmpl in (CHROM_X_MATCH, CHROM_Y_MATCH):
                    chrom_targeted_this_string = True
        if _CHROM_TOKEN.search(text) and not chrom_targeted_this_string:
            matches.append(
                TemplateMatch(source_index=i, template=CHROM_X_MATCH, target=0.0)
            )
            matches.append(
                TemplateMatch(source_index=i, template=CHROM_Y_MATCH, target=0.0)
            )
    return matches


def element_kind_for_objective(text: str) -> str | None:
    """Return the element kind of the first template that matches ``text``,
    or ``None`` if no template does.

    Replaces the pre-refactor ``orchestrator._KIND_TO_ELEMENT_KIND`` dispatch
    that keyed on typed-class ``.kind`` strings — now the LOOKUP is done
    once from the free-text side, no typed-object intermediate.
    """
    for tmpl in TARGETED_TEMPLATES:
        if tmpl.regex.search(text):
            return tmpl.element_kind
    if _CHROM_TOKEN.search(text):
        return CHROM_X_MATCH.element_kind
    return None


# ---------------------------------------------------------------------------
# Program assembly. Templates→source assembly lives here (not in
# objectives_transform) so the templates module owns the full "how residuals
# become Python" surface. The assembled source is then wrapped in an
# ObjectiveProgram by objectives_transform.render_objective_program — one
# import direction only.
# ---------------------------------------------------------------------------


_FUNCTION_PREAMBLE = (
    "def objective(sim_output):\n"
    '    """{rationale}"""\n'
    "    out = sim_output.result.outgoing\n"
    "    losses = {{}}\n"
)

_CHROMATICITY_GUARD = (
    '    chrom = getattr(sim_output, "chromaticity", None)\n'
    "    if chrom is None or not chrom.well_defined:\n"
    "        return None\n"
)

# The final-β fallback body — used only when a caller with no
# other scorable input explicitly asks for it. NOT part of match_templates'
# vocabulary (which returns [] on an unmatched input); the caller applies this
# by name when it has decided a fallback is safe.
FINAL_BETA_KEYS: tuple[str, ...] = ("final_beta_x", "final_beta_y")
_FINAL_BETA_LINES = (
    '    losses["final_beta_x"] = float(out.beta_x_m)\n'
    '    losses["final_beta_y"] = float(out.beta_y_m)\n'
)


class AssembledProgram(NamedTuple):
    """Pieces the caller in :mod:`objectives_transform` wraps in an
    ObjectiveProgram. Not a dataclass on the ObjectiveProgram itself to keep
    the one-way import direction (this module → nothing from
    objectives_transform)."""

    source: str
    expected_keys: list[str]
    expected_targets: dict[str, float]


def assemble_from_matches(
    matches: list[TemplateMatch],
    rationale: str,
) -> AssembledProgram:
    """Render a list of :class:`TemplateMatch` into a full objective function.

    Deduplicates per residual key — if the user types ``beta_x = 3`` twice on
    the same objective, the residual is emitted once (first target wins). The
    chromaticity guard block is inserted exactly once, above the chromaticity
    residual lines, when any chromaticity template fired.

    Requires at least one match. Callers with an empty match list should call
    :func:`assemble_final_beta_fallback` when they've decided a fallback is
    warranted (empty objectives list AND deterministic-only path).
    """
    if not matches:
        raise ValueError(
            "assemble_from_matches requires at least one TemplateMatch; "
            "callers wanting the final-β fallback should call "
            "assemble_final_beta_fallback"
        )
    non_chrom_lines: list[str] = []
    chrom_lines: list[str] = []
    expected_keys: list[str] = []
    expected_targets: dict[str, float] = {}
    for m in matches:
        key = m.template.residual_key
        if key in expected_targets:
            continue
        rendered = m.template.source_line.format(target=m.target)
        if m.template.element_kind == "sextupole":
            chrom_lines.append(rendered)
        else:
            non_chrom_lines.append(rendered)
        expected_keys.append(key)
        expected_targets[key] = m.target
    body = _FUNCTION_PREAMBLE.format(rationale=rationale.replace('"""', "'''"))
    for line in non_chrom_lines:
        body += line + "\n"
    if chrom_lines:
        body += _CHROMATICITY_GUARD
        for line in chrom_lines:
            body += line + "\n"
    body += "    return losses\n"
    return AssembledProgram(
        source=body,
        expected_keys=expected_keys,
        expected_targets=expected_targets,
    )


def assemble_final_beta_fallback(rationale: str) -> AssembledProgram:
    """Assemble the ``final_beta_x`` + ``final_beta_y`` fallback program.

    Used when the caller has decided a scorable surface is needed AND the
    input yielded no template matches. This is a load-bearing DEFAULT-only
    choice — the templates module never picks it automatically; the caller
    (``render_objective_program``) picks it after checking whether an LLM is
    available and whether the user's intent should refuse-loudly instead
    (see ``ObjectivesUnprocessable`` in ``objectives_transform``).
    """
    body = _FUNCTION_PREAMBLE.format(rationale=rationale.replace('"""', "'''"))
    body += _FINAL_BETA_LINES
    body += "    return losses\n"
    return AssembledProgram(
        source=body,
        expected_keys=list(FINAL_BETA_KEYS),
        expected_targets={},
    )


# ---------------------------------------------------------------------------
# Reporter integration. The reporter needs to render "β_x [m]: initial=3.0 →
# tuned=2.5" rows keyed on residual name; these dicts replace the per-class
# helpers (``_describe_twiss_match`` / ``_describe_chromaticity_match``) the
# pre-refactor optimization/reporter code carried.
# ---------------------------------------------------------------------------

LABEL_BY_KEY: dict[str, str] = {
    "beta_x_match": "β_x at exit",
    "beta_y_match": "β_y at exit",
    "alpha_x_match": "α_x at exit",
    "alpha_y_match": "α_y at exit",
    "chrom_x_match": "ξ_x",
    "chrom_y_match": "ξ_y",
    "final_beta_x": "β_x at exit",
    "final_beta_y": "β_y at exit",
}

UNIT_BY_KEY: dict[str, str | None] = {
    "beta_x_match": "m",
    "beta_y_match": "m",
    "alpha_x_match": None,
    "alpha_y_match": None,
    "chrom_x_match": None,
    "chrom_y_match": None,
    "final_beta_x": "m",
    "final_beta_y": "m",
}

# The canonical residual key set the templates own — used by
# ``optimization.evaluate_objectives`` to decide whether a problem needs
# the three-energy chromaticity re-track, and by ``server._evaluate_run_quality``
# to decide whether the run had a scorable objective.
CHROMATICITY_KEYS: frozenset[str] = frozenset({"chrom_x_match", "chrom_y_match"})
SCORABLE_MATCH_KEYS: frozenset[str] = frozenset(
    {
        "beta_x_match",
        "beta_y_match",
        "alpha_x_match",
        "alpha_y_match",
        "chrom_x_match",
        "chrom_y_match",
    }
)
