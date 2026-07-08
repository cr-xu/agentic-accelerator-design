"""Typed BO objectives + the loose-text → typed transformation.

The transformation is the important-validation boundary the mentor called out
(see ParsedRequirements docstring): the loose input has full freedom, and the
typed output is what the optimizer, judge, and reporter all read. Content
typing belongs here, not on the initial parse.

Today the mapping is regex-based (`transform_objectives_regex`). When the
multi-stage orchestrator lands an LLM call will replace the regex step; the
typed output classes below are the fixed contract both variants produce.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

from .models import ParsedRequirements


class TwissMatch(BaseModel):
    kind: Literal["twiss_match"] = "twiss_match"
    beta_x_m: float | None = None
    beta_y_m: float | None = None
    alpha_x: float | None = None
    alpha_y: float | None = None


class ChromaticityMatch(BaseModel):
    kind: Literal["chromaticity_match"] = "chromaticity_match"
    chromaticity_x: float | None = None
    chromaticity_y: float | None = None


class MinimizeFinalBeta(BaseModel):
    kind: Literal["minimize_final_beta"] = "minimize_final_beta"
    planes: list[str] = Field(default_factory=lambda: ["x", "y"])


class FreeTextObjective(BaseModel):
    """Objective the transformation couldn't map to a scalar loss. Recorded
    in the objective description so the LLM judge/reporter still sees it;
    contributes no BO objective."""

    kind: Literal["free_text"] = "free_text"
    description: str


TypedObjective = Annotated[
    Union[TwissMatch, ChromaticityMatch, MinimizeFinalBeta, FreeTextObjective],
    Field(discriminator="kind"),
]


# Regex library for the loose-text → typed transformation. Case-insensitive.
# Recognizes patterns like "beta_x = 3", "β_x → 3.0 m", "match beta_x to 3.0",
# "alpha_y = 0", "chromaticity_x = 0.0".
_BETA_PATTERN = re.compile(
    r"(?:β|beta)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*(-?[\d.]+)",
    re.IGNORECASE,
)
_ALPHA_PATTERN = re.compile(
    r"(?:α|alpha)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*(-?[\d.]+)",
    re.IGNORECASE,
)
_CHROM_TOKEN = re.compile(r"chromaticit(?:y|ies)", re.IGNORECASE)
_CHROM_TARGETED = re.compile(
    r"(?:ξ|xi|chromaticity)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*(-?[\d.]+)",
    re.IGNORECASE,
)


def _parse_objective_text(text: str) -> list[TypedObjective]:
    """Best-effort regex parse of one free-text objective into typed BO
    objectives. Returns an empty list when nothing recognizable was found —
    the caller decides whether to fall back to :class:`MinimizeFinalBeta` or
    record the text as a :class:`FreeTextObjective`.
    """
    typed: list[TypedObjective] = []
    twiss = TwissMatch()
    for match in _BETA_PATTERN.finditer(text):
        plane, value = match.group(1).lower(), float(match.group(2))
        if plane == "x":
            twiss.beta_x_m = value
        else:
            twiss.beta_y_m = value
    for match in _ALPHA_PATTERN.finditer(text):
        plane, value = match.group(1).lower(), float(match.group(2))
        if plane == "x":
            twiss.alpha_x = value
        else:
            twiss.alpha_y = value
    if any(
        v is not None
        for v in (twiss.beta_x_m, twiss.beta_y_m, twiss.alpha_x, twiss.alpha_y)
    ):
        typed.append(twiss)

    if _CHROM_TOKEN.search(text):
        chrom = ChromaticityMatch()
        for match in _CHROM_TARGETED.finditer(text):
            plane, value = match.group(1).lower(), float(match.group(2))
            if plane == "x":
                chrom.chromaticity_x = value
            else:
                chrom.chromaticity_y = value
        if chrom.chromaticity_x is None and chrom.chromaticity_y is None:
            # "correct chromaticity" without a specific value → both to 0.
            chrom.chromaticity_x = 0.0
            chrom.chromaticity_y = 0.0
        typed.append(chrom)

    return typed


def transform_objectives_regex(
    requirements: ParsedRequirements,
) -> list[TypedObjective]:
    """Regex-based loose-text → typed BO objective transform.

    The deterministic path used in test mode and as the fallback when the
    LLM transform is unavailable. Falls back to :class:`MinimizeFinalBeta`
    when no objective is recognized so a BO run always has something to
    optimize; unrecognized text is recorded as :class:`FreeTextObjective`
    so the LLM judge/reporter still sees the intent even when the executor
    cannot score it.
    """
    typed: list[TypedObjective] = []

    for text in requirements.objectives:
        text = text.strip()
        if not text:
            continue
        recognized = _parse_objective_text(text)
        if recognized:
            typed.extend(recognized)
        else:
            typed.append(FreeTextObjective(description=text[:400]))

    if not any(
        isinstance(o, (TwissMatch, ChromaticityMatch, MinimizeFinalBeta)) for o in typed
    ):
        # Nothing scorable — inject the default "just focus" so BO has a
        # scalar surface.
        typed.append(MinimizeFinalBeta())

    return typed
