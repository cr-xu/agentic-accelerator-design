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

import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter

from .config import LLMRuntimeConfig
from .models import ParsedRequirements
from .simulation import MissingDependencyError

logger = logging.getLogger(__name__)

CompletionClient = Callable[..., Any]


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


_SYSTEM_PROMPT = (
    "You map each free-text accelerator design objective into one or more "
    "typed objects the optimizer, judge, and reporter can score. Return ONLY "
    "a JSON array (no markdown fences, no commentary). "
    "Each element must be one of four discriminated shapes, keyed by 'kind': "
    '{"kind": "twiss_match", "beta_x_m": <float|null>, "beta_y_m": '
    '<float|null>, "alpha_x": <float|null>, "alpha_y": <float|null>} — use '
    "for any 'match β/α to a target value' phrasing (metres for β, "
    "dimensionless for α); omit or null the sub-fields the user did not name. "
    '{"kind": "chromaticity_match", "chromaticity_x": <float|null>, '
    '"chromaticity_y": <float|null>} — use when the user names a ξ target or '
    "says 'correct chromaticity' (default both to 0.0 if the user gave no "
    "value). "
    '{"kind": "minimize_final_beta", "planes": ["x"|"y"|both]} — use for '
    "'minimize β at exit', 'focus tightly', or when the user only asks for "
    "small final spot size without naming a value. "
    '{"kind": "free_text", "description": "<verbatim user text ≤400 chars>"} '
    "— use ONLY when the objective genuinely cannot be mapped to any of the "
    "three above (e.g. 'keep the beam through', 'preserve emittance'). The "
    "reporter and judge still see this; the optimizer skips it. "
    "Preserve the user's ordering. Split a compound objective like 'match "
    "beta_x = 3 and correct chromaticity_x = 0' into two array entries. "
    "Do NOT invent numeric targets the user did not state."
)


_OBJECTIVES_LIST_ADAPTER = TypeAdapter(list[TypedObjective])


def transform_objectives(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> list[TypedObjective]:
    """LLM-driven loose-text → typed BO objective transform.

    Falls back to :func:`transform_objectives_regex` on any LLM/parse failure
    so a broken model or malformed response never blocks a run. The fallback
    is intentional — the multi-stage orchestrator will call this once per
    run, and a spurious LLM outage should degrade to the deterministic path
    rather than fail the whole pipeline.
    """
    if not any(text.strip() for text in requirements.objectives):
        # Nothing for the LLM to transform — regex path handles the "inject
        # MinimizeFinalBeta" fallback identically and skips the network call.
        return transform_objectives_regex(requirements)

    try:
        client = completion_client or _load_litellm_completion()
        response = client(
            model=config.litellm_model,
            api_key=config.api_key,
            api_base=str(config.api_base),
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(requirements)},
            ],
        )
        text = _response_text(response)
        raw = _extract_json_array(text)
        typed = _OBJECTIVES_LIST_ADAPTER.validate_python(raw)
    except Exception as exc:
        # Deliberately broad: any LLM/parse failure (network, auth, malformed
        # JSON, schema mismatch, litellm import) degrades to the deterministic
        # regex path rather than failing the whole pipeline. The judge/reporter
        # will still see the raw free-text objectives via ParsedRequirements.
        logger.warning(
            "LLM objectives transform failed (%s); falling back to regex path",
            exc,
        )
        return transform_objectives_regex(requirements)

    if not any(
        isinstance(o, (TwissMatch, ChromaticityMatch, MinimizeFinalBeta)) for o in typed
    ):
        # Same safety net as the regex path: BO always needs a scorable
        # objective. The LLM returned only free-text entries — keep them for
        # the judge/reporter and inject the default focus objective.
        typed.append(MinimizeFinalBeta())

    return typed


def _build_user_prompt(requirements: ParsedRequirements) -> str:
    payload = {
        "goal": requirements.goal,
        "objectives": list(requirements.objectives),
    }
    return "Design goal + free-text objectives:\n" + json.dumps(payload, indent=2)


def _extract_json_array(text: str) -> list[Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0].strip()
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(
            f"expected a JSON array of typed objectives, got {type(data).__name__}"
        )
    return data


def _response_text(response: Any) -> str:
    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return message["content"]
    return message.content


def _load_litellm_completion() -> CompletionClient:
    try:
        from litellm import completion
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise MissingDependencyError(
            "LLM objectives transform requires `litellm`; run `uv sync`."
        ) from exc
    return completion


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


# ---------------------------------------------------------------------------
# ObjectiveProgram (M2): LLM writes a Python objective function; the four
# typed classes above are the legacy path the consumer swap will delete. This
# section adds the new machinery alongside — no consumer wires into it yet.
# ---------------------------------------------------------------------------


@dataclass
class ObjectiveProgram:
    """LLM-written (or hand-authored fallback) objective function for BO.

    ``source`` defines a callable ``def objective(sim_output) -> dict[str, float]``
    whose returned dict is fed directly to Xopt as per-objective residuals to
    MINIMIZE. All maximize/target/sign handling lives IN the source itself, not
    in the surrounding pipeline — the transform (LLM or regex) is responsible
    for baking those in.

    ``name`` identifies the program in logs, reuse, and the M4 memory library;
    ``rationale`` is a short physics explanation the reporter surfaces so a
    physicist can sanity-check the translation (e.g. "|R_16|/σ_x proxy; assumes
    no RF between injection and screen").
    """

    name: str
    source: str
    rationale: str = ""


def compile_objective_program(
    program: ObjectiveProgram,
) -> Callable[[Any], dict[str, float] | None]:
    """Compile the program's source once and return the ``objective(sim_output)``
    callable. Raises ``SyntaxError`` if the source doesn't parse, ``ValueError``
    if it doesn't define a callable named ``objective``."""
    namespace: dict[str, Any] = {}
    code = compile(program.source, f"<objective:{program.name}>", "exec")
    exec(code, namespace)
    fn = namespace.get("objective")
    if fn is None or not callable(fn):
        raise ValueError(
            f"ObjectiveProgram {program.name!r} source did not define a "
            "callable named `objective`"
        )
    return fn


def run_objective_program(
    fn: Callable[[Any], dict[str, float] | None], sim_output: Any
) -> dict[str, float] | None:
    """Invoke a compiled objective function and validate its return.

    Returns ``None`` on any exception, or on a return that isn't a
    ``dict[str, finite float]`` — the same signal :func:`evaluate_objectives`
    uses for a failed simulation, so BO logs the iteration as infeasible and
    keeps going instead of crashing the whole run.
    """
    try:
        result = fn(sim_output)
    except Exception as exc:
        logger.warning("Objective function raised: %s", exc)
        return None
    if not isinstance(result, dict):
        logger.warning(
            "Objective function returned %s; expected dict[str, float]",
            type(result).__name__,
        )
        return None
    losses: dict[str, float] = {}
    for key, value in result.items():
        if not isinstance(key, str):
            logger.warning("Objective residual key %r is not a string", key)
            return None
        try:
            v = float(value)
        except (TypeError, ValueError):
            logger.warning(
                "Objective residual %r has non-numeric value %r", key, value
            )
            return None
        if not math.isfinite(v):
            logger.warning("Objective residual %r is non-finite (%r)", key, v)
            return None
        losses[key] = v
    return losses


def transform_objectives_regex_to_program(
    requirements: ParsedRequirements,
) -> ObjectiveProgram:
    """Regex-driven fallback that emits an :class:`ObjectiveProgram` whose
    source hand-computes the same residuals today's typed-class evaluator
    would — TwissMatch (β/α normalized/absolute residuals) and MinimizeFinalBeta.

    Chromaticity match is intentionally NOT translated here: its residual needs
    a three-energy re-track with access to the lattice, which lives outside the
    ``sim_output`` surface an objective function can reach. A rationale note
    records that so the caller (or M4 memory review) can see what was skipped.
    """
    typed = transform_objectives_regex(requirements)
    lines: list[str] = [
        "def objective(sim_output):",
        '    """Auto-generated regex-fallback objective."""',
        "    out = sim_output.result.outgoing",
        "    losses = {}",
    ]
    notes: list[str] = []
    scorable_emitted = False
    for obj in typed:
        if isinstance(obj, TwissMatch):
            if obj.beta_x_m is not None:
                lines.append(
                    f'    losses["beta_x_match"] = '
                    f"((out.beta_x_m - {obj.beta_x_m!r}) / {obj.beta_x_m!r}) ** 2"
                )
                scorable_emitted = True
            if obj.beta_y_m is not None:
                lines.append(
                    f'    losses["beta_y_match"] = '
                    f"((out.beta_y_m - {obj.beta_y_m!r}) / {obj.beta_y_m!r}) ** 2"
                )
                scorable_emitted = True
            if obj.alpha_x is not None:
                lines.append(
                    f'    losses["alpha_x_match"] = '
                    f"(out.alpha_x - {obj.alpha_x!r}) ** 2"
                )
                scorable_emitted = True
            if obj.alpha_y is not None:
                lines.append(
                    f'    losses["alpha_y_match"] = '
                    f"(out.alpha_y - {obj.alpha_y!r}) ** 2"
                )
                scorable_emitted = True
        elif isinstance(obj, MinimizeFinalBeta):
            planes = obj.planes or ["x", "y"]
            if "x" in planes:
                lines.append('    losses["final_beta_x"] = float(out.beta_x_m)')
                scorable_emitted = True
            if "y" in planes:
                lines.append('    losses["final_beta_y"] = float(out.beta_y_m)')
                scorable_emitted = True
        elif isinstance(obj, ChromaticityMatch):
            notes.append(
                "chromaticity match not translated by regex fallback "
                "(needs 3-energy re-track outside sim_output surface)"
            )
        elif isinstance(obj, FreeTextObjective):
            notes.append(f"free-text objective not translated: {obj.description[:100]}")
    if not scorable_emitted:
        lines.extend(
            [
                '    losses["final_beta_x"] = float(out.beta_x_m)',
                '    losses["final_beta_y"] = float(out.beta_y_m)',
            ]
        )
        notes.append(
            "no scorable objectives recognized; falling back to minimize final β"
        )
    lines.append("    return losses")
    source = "\n".join(lines) + "\n"
    rationale = " · ".join(notes) if notes else "regex-derived from free-text objectives"
    return ObjectiveProgram(
        name="regex_fallback", source=source, rationale=rationale
    )
