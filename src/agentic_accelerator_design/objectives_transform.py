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

import ast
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
from .objective_memory import (
    format_memory_for_prompt,
    load_memory,
    save_program,
)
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
# "alpha_y = 0", "chromaticity_x = 0.0", "beta_x = 1e-05", "eta_y = 2.5E+7".
#
# The value group accepts scientific notation (`1e-5`, `2.5E+7`, `+3.14e0`)
# in addition to plain decimals — required for round-trip safety with
# ``synthesize_free_text_from_typed``, which formats large / small numeric
# targets with `:g` (produces sci notation outside the ~1e-4 .. 1e6 range).
# The bare `[\d.]+` pattern used before this widening captured only the
# mantissa on sci-notation input, silently planting the wrong target value
# in the compiled objective program.
_NUMBER_VALUE = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_BETA_PATTERN = re.compile(
    rf"(?:β|beta)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*({_NUMBER_VALUE})",
    re.IGNORECASE,
)
_ALPHA_PATTERN = re.compile(
    rf"(?:α|alpha)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*({_NUMBER_VALUE})",
    re.IGNORECASE,
)
_CHROM_TOKEN = re.compile(r"chromaticit(?:y|ies)", re.IGNORECASE)
_CHROM_TARGETED = re.compile(
    rf"(?:ξ|xi|chromaticity)[_\s]*(x|y)\s*(?:=|:|to|of|is|→|->)\s*({_NUMBER_VALUE})",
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
    """Compile the program's source in the H1 sandbox and return the
    ``objective(sim_output)`` callable.

    The sandbox (see :mod:`.objective_sandbox`) enforces:
      * Static AST validation — non-allowlisted imports, forbidden
        builtins (``exec`` / ``open`` / ``__import__`` / ...), and
        dunder attribute access all get rejected at compile time.
      * Runtime namespace restriction — the compiled function runs
        with a curated ``__builtins__`` dict that omits I/O helpers
        and installs a restricted ``__import__``.

    Raises:
      * :class:`SandboxViolationError` when the AST layer flags any
        violation. The message lists every violation so a downstream
        retry loop can hand the LLM one consolidated fix list.
      * :class:`SyntaxError` (via ``SandboxViolationError`` wrapping)
        when the source doesn't parse.
      * :class:`ValueError` when the source parses but doesn't define
        a top-level callable named ``objective``.
    """
    from .objective_sandbox import compile_sandboxed

    return compile_sandboxed(program.source, program.name)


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
    chrom_lines: list[str] = []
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
            # ξ is computed by evaluate_objectives via three-energy tracking
            # and attached to sim_output.chromaticity before the program runs;
            # we emit source that reads it (guarded on well_defined) and
            # matches the typed-class residual formula bit-for-bit.
            if obj.chromaticity_x is not None:
                chrom_lines.append(
                    f"    if chrom.xi_x is not None:\n"
                    f'        losses["chrom_x_match"] = ('
                    f"(chrom.xi_x - {obj.chromaticity_x!r}) / "
                    f"max(abs({obj.chromaticity_x!r}), 0.1)) ** 2"
                )
                scorable_emitted = True
            if obj.chromaticity_y is not None:
                chrom_lines.append(
                    f"    if chrom.xi_y is not None:\n"
                    f'        losses["chrom_y_match"] = ('
                    f"(chrom.xi_y - {obj.chromaticity_y!r}) / "
                    f"max(abs({obj.chromaticity_y!r}), 0.1)) ** 2"
                )
                scorable_emitted = True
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
    if chrom_lines:
        # Guard: chromaticity may not be attached (evaluate_objectives only
        # computes it when the problem includes a ξ objective) OR the lattice
        # may be unstable (well_defined False). Either way, treat the whole
        # evaluation as infeasible — matches the typed-class evaluator, which
        # returns None from evaluate_objectives on unstable chromaticity.
        lines.append('    chrom = getattr(sim_output, "chromaticity", None)')
        lines.append("    if chrom is None or not chrom.well_defined:")
        lines.append("        return None")
        lines.extend(chrom_lines)
    lines.append("    return losses")
    source = "\n".join(lines) + "\n"
    rationale = " · ".join(notes) if notes else "regex-derived from free-text objectives"
    return ObjectiveProgram(
        name="regex_fallback", source=source, rationale=rationale
    )


_PROGRAM_SYSTEM_PROMPT = (
    "You write Python objective functions for a Bayesian-optimization loop "
    "that tunes accelerator lattices. Given free-text design objectives, "
    "return exactly one Python function:\n"
    "\n"
    "    def objective(sim_output) -> dict[str, float]:\n"
    "        ...\n"
    "\n"
    "The dict's values are treated as MINIMIZE residuals by the BO layer. "
    "Bake ALL sign/scale/target logic INTO the function:\n"
    "  - Hit a target T: return ((actual - T) / max(abs(T), 1e-6)) ** 2  "
    "(normalized squared residual; 0 when on target)\n"
    "  - MAXIMIZE a quantity Q: return -Q  (BO minimizes → effect is maximize)\n"
    "  - Enforce constraint X >= T: return max(T - X, 0.0) ** 2  "
    "(zero when satisfied, positive penalty otherwise)\n"
    "  - Multiple independent objectives → multiple dict keys; MOBO Pareto-optimizes them.\n"
    "\n"
    "sim_output fields you can read:\n"
    "  sim_output.result.status: 'ok' | 'failed'\n"
    "  sim_output.result.outgoing: TwissPoint at exit with fields:\n"
    "    beta_x_m, beta_y_m, alpha_x, alpha_y  (Twiss)\n"
    "    sigma_x_m, sigma_y_m  (RMS beam size, metres)\n"
    "    dispersion_x_m, dispersion_y_m  (η, metres)\n"
    "    energy_eV\n"
    "  sim_output.result.incoming: same shape at entrance\n"
    "  sim_output.result.per_element: list[TwissPoint] — one per element boundary "
    "(per_element[0] is entrance, per_element[-1] is exit)\n"
    "  sim_output.result.total_length_m\n"
    "  sim_output.result.warnings: list[str]\n"
    "\n"
    "If sim_output is a CheetahOutput (backend='cheetah'), sim_output.per_element_full "
    "is also available: list[CheetahPerElement] with the widened fields:\n"
    "    s_m, name, kind  (per-element identifiers; name/kind are None for the "
    "entrance entry)\n"
    "    sigma_tau_m  (bunch length)\n"
    "    sigma_p  (relative momentum spread)\n"
    "    mu_x_m, mu_y_m  (trajectory centroid position)\n"
    "    emittance_x_normalized_m_rad, emittance_y_normalized_m_rad\n"
    "    num_particles_alive\n"
    "    (plus every TwissPoint field)\n"
    "\n"
    "If sim_output is an ElegantOutput (backend='elegant'), sim_output.per_element_full "
    "is available: list[ElegantPerElement] with the widened fields:\n"
    "    s_m, name, kind  (name is Elegant's ElementName with a _<occurrence> "
    "suffix, kind is ElementType; both are '' for older Elegant releases that "
    "don't emit those columns)\n"
    "    psi_x, psi_y  (phase advances, radians)\n"
    "    dispersion_x_prime, dispersion_y_prime  (η'_x, η'_y — dispersion "
    "derivatives)\n"
    "    matrix_R_cumulative  (6×6 nested list mapping canonical variables "
    "(x, x', y, y', z, δp/p) from beamline origin to this s-position; None if "
    "Elegant's matrix output failed to parse — guard with `if entry.matrix_R_cumulative "
    "is None: return None`. Row i / column j is Elegant's R_{i+1}{j+1}, so R_16 is "
    "matrix_R_cumulative[0][5] and R_56 is matrix_R_cumulative[4][5].)\n"
    "    (plus every TwissPoint field)\n"
    "  For per-element lookups by name, iterate sim_output.per_element_full and "
    "match on .name (case-insensitive prefix works because of the _1 suffix).\n"
    "  Momentum resolution at a spectrometer screen (the canonical Elegant-side "
    "objective this unlocks):\n"
    "    def objective(sim_output):\n"
    "        exit = sim_output.per_element_full[-1]\n"
    "        if exit.matrix_R_cumulative is None or exit.sigma_x_m <= 0:\n"
    "            return None\n"
    "        r16 = exit.matrix_R_cumulative[0][5]\n"
    "        return {'momentum_resolution': -abs(r16) / exit.sigma_x_m}\n"
    "\n"
    "For CHROMATICITY objectives (ξ_x, ξ_y), the evaluator pre-computes ξ via "
    "three-energy tracking and attaches it to sim_output.chromaticity BEFORE "
    "invoking your function. Read it via:\n"
    "  chrom = getattr(sim_output, 'chromaticity', None)\n"
    "  if chrom is None or not chrom.well_defined:\n"
    "      return None  # infeasible — unstable lattice or no ξ objective declared\n"
    "  chrom.xi_x, chrom.xi_y  # both may be None if not requested; guard before reading\n"
    "Returning None from the function signals infeasible to BO the same way a "
    "failed simulation does; do this whenever ξ isn't well-defined so BO logs the "
    "iteration and moves on instead of scoring garbage.\n"
    "\n"
    "Rules:\n"
    "  - Include a top-of-file docstring naming the physics quantity and any "
    "load-bearing assumptions.\n"
    "  - Use only stdlib + `math`. Do not import numpy/scipy/sdds (those come later).\n"
    "  - Do not raise; if a required field is missing/nan, return a large positive "
    "residual (e.g. 1e6).\n"
    "  - Do not print, log, read files, spawn subprocesses, or import anything "
    "the user didn't name.\n"
    "\n"
    "Return only the Python source (optional ```python fences). No prose "
    "outside the code."
)


_CODE_FENCE_RE = re.compile(r"^```(?:python)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _parse_program_response(text: str) -> tuple[str, str]:
    """Extract Python source and rationale from an LLM response.

    Strips optional ```python fences. Rationale comes from the source's
    module docstring when present (LLM is told to include one). Returns
    ``(source, rationale)``; rationale is ``""`` when the LLM didn't add
    a docstring. The returned source always ends with a newline so
    :func:`compile` doesn't complain.
    """
    text = text.strip()
    match = _CODE_FENCE_RE.match(text)
    source = match.group(1) if match else text
    source = source.strip() + "\n"
    rationale = ""
    try:
        tree = ast.parse(source)
        docstring = ast.get_docstring(tree)
        if docstring:
            rationale = docstring.strip()[:400]
    except SyntaxError:
        # Let compile_objective_program surface the syntax error at the
        # caller so it can fall back to the regex path with a clear log.
        pass
    return source, rationale


def transform_objectives_to_program(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> ObjectiveProgram:
    """LLM-driven loose-text → :class:`ObjectiveProgram`.

    Falls back to :func:`transform_objectives_regex_to_program` on any
    failure (LLM outage, unparseable source, source that doesn't define
    a callable ``objective``) so an LLM problem never blocks a run. The
    fallback is deliberate — the multi-stage orchestrator will call this
    once per stage and a transient LLM issue should degrade to the
    deterministic path rather than kill the pipeline.
    """
    if not any(text.strip() for text in requirements.objectives):
        return transform_objectives_regex_to_program(requirements)

    # Load the memory library so the transform prompt can teach the LLM
    # by example. Empty on first run; grows as programs save themselves
    # after a successful LLM transform below.
    memory_entries = load_memory()
    memory_block = format_memory_for_prompt(memory_entries)
    user_prompt = _build_user_prompt(requirements)
    if memory_block:
        user_prompt = f"{memory_block}\n\n{user_prompt}"

    try:
        client = completion_client or _load_litellm_completion()
        response = client(
            model=config.litellm_model,
            api_key=config.api_key,
            api_base=str(config.api_base),
            messages=[
                {"role": "system", "content": _PROGRAM_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = _response_text(response)
        source, rationale = _parse_program_response(text)
        program = ObjectiveProgram(
            name="llm_generated", source=source, rationale=rationale
        )
        # Compile once to validate the source parses and defines a callable
        # `objective`; the caller will re-compile at run start (that's cheap
        # and lets each caller cache the compiled fn), but if the source
        # itself is broken we want to fall back before returning.
        compile_objective_program(program)
    except Exception as exc:
        logger.warning(
            "LLM objective-program transform failed (%s); falling back to "
            "regex path",
            exc,
        )
        return transform_objectives_regex_to_program(requirements)

    # Save the successful program to the memory library so the next run
    # can see it as a reuse example. Same source → same filename →
    # idempotent write.
    try:
        save_program(program.name, program.source)
    except OSError as exc:
        logger.warning("could not save objective program to memory: %s", exc)

    return program


def synthesize_free_text_from_typed(
    typed_objectives: list[TypedObjective],
) -> list[str]:
    """Convert a typed-objective list back into free-text lines the LLM
    transform prompt (and the regex re-parser) can consume.

    Round-trip-safe with :func:`transform_objectives_regex`: the emitted
    strings match the regex patterns exactly, so re-parsing the output
    reproduces the input typed classes bit-for-bit.

    Used by the multi-stage orchestrator to build a stage-specific
    :class:`ParsedRequirements` (via ``base_reqs.model_copy(update=...)``)
    when generating per-stage :class:`ObjectiveProgram` s. Freed of the
    user's original phrasing, but every load-bearing target value is
    preserved — which is what the LLM needs to write the residual
    formulas.
    """
    lines: list[str] = []
    for obj in typed_objectives:
        if isinstance(obj, TwissMatch):
            parts: list[str] = []
            if obj.beta_x_m is not None:
                parts.append(f"beta_x = {obj.beta_x_m:g} m")
            if obj.beta_y_m is not None:
                parts.append(f"beta_y = {obj.beta_y_m:g} m")
            if obj.alpha_x is not None:
                parts.append(f"alpha_x = {obj.alpha_x:g}")
            if obj.alpha_y is not None:
                parts.append(f"alpha_y = {obj.alpha_y:g}")
            if parts:
                lines.append("match " + ", ".join(parts))
        elif isinstance(obj, ChromaticityMatch):
            parts = []
            if obj.chromaticity_x is not None:
                parts.append(f"chromaticity_x = {obj.chromaticity_x:g}")
            if obj.chromaticity_y is not None:
                parts.append(f"chromaticity_y = {obj.chromaticity_y:g}")
            if parts:
                lines.append("correct " + ", ".join(parts))
        elif isinstance(obj, MinimizeFinalBeta):
            planes = obj.planes or ["x", "y"]
            lines.append(f"minimize final beta_{'_'.join(planes)}".rstrip("_"))
        elif isinstance(obj, FreeTextObjective):
            lines.append(obj.description)
    return lines


def transform_stage_typed_to_program(
    stage_typed_objectives: list[TypedObjective],
    base_requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> ObjectiveProgram:
    """Per-stage :class:`ObjectiveProgram` for the multi-stage orchestrator.

    Synthesizes free-text descriptions from ``stage_typed_objectives`` (the
    subset of a run's ``typed_objectives`` this stage optimizes),
    substitutes them into a copy of ``base_requirements``, and delegates to
    :func:`transform_objectives_to_program` — so the LLM sees only THIS
    stage's targets when writing the residual function, and the resulting
    program's rationale explains the physics of ONE sub-goal instead of
    the whole run's tangle. Everything else about the request (beam,
    constraints, incoming) stays consistent with the run-level context.

    Falls through the same regex-fallback path as
    :func:`transform_objectives_to_program` on any LLM failure — a
    transient outage degrades to the deterministic per-stage program
    rather than blocking the stage.
    """
    stage_text = synthesize_free_text_from_typed(stage_typed_objectives)
    stage_reqs = base_requirements.model_copy(update={"objectives": stage_text})
    return transform_objectives_to_program(stage_reqs, config, completion_client)


def program_covers_problem(
    program: ObjectiveProgram,
    expected_objective_names: set[str],
    sample_sim_output: Any,
) -> bool:
    """Dry-run ``program`` on ``sample_sim_output`` and report whether the
    returned residual dict includes every name in ``expected_objective_names``.

    Consumers call this before opting into the program path so a program that
    doesn't cover the current problem (e.g. the regex fallback for a run with
    chromaticity objectives — the regex path deliberately skips ξ, which needs
    a three-energy re-track outside sim_output) silently falls back to today's
    typed-class evaluator instead of returning ``None`` on every iteration and
    starving BO.

    Returns ``False`` when the program fails to compile, raises during the dry
    run, returns a non-dict / non-finite value, or produces a residual set that
    doesn't include every expected key.
    """
    try:
        fn = compile_objective_program(program)
        losses = run_objective_program(fn, sample_sim_output)
    except Exception:
        return False
    if losses is None:
        return False
    return expected_objective_names.issubset(losses.keys())
