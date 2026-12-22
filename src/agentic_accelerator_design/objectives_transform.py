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
from .objectives_templates import (
    assemble_final_beta_fallback,
    assemble_from_matches,
    match_templates,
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
        # scalar surface. Warn loudly because this is a footgun: a user who
        # typed a specific goal and hit this branch got minimize-β without
        # any signal that their intent was silently overridden. Post-D the
        # unified parser should synthesize scorable typed objectives from
        # any prose the user provided, so this branch should only fire on
        # genuinely-empty objectives (no prompt, no LLM synthesis, no
        # regex-recognizable prose).
        original_objectives = list(requirements.objectives)
        logger.warning(
            "No scorable objective recognized in %d free-text entries "
            "(%r); injecting default MinimizeFinalBeta(). This usually "
            "means the parser LLM was unavailable and the regex fallback "
            "couldn't recognize the user's prose — surface a "
            "parser_fallback_reason or expand the regex vocabulary if "
            "this fires unexpectedly.",
            len(original_objectives),
            original_objectives[:3] if original_objectives else "empty",
        )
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

    ``expected_keys`` is the set of residual keys the program's ``return {…}``
    statements produce. Populated at construction time (regex path emits them
    inline; LLM path uses :func:`extract_program_expected_keys` on the source).
    ``None`` when extraction failed (dynamic keys, unparseable source, no
    literal dict returns). In that case the optimizer discovers the names from
    the program output on the actual starting lattice. When non-empty, this is the AUTHORITATIVE
    source of truth for ``problem.objectives.keys()`` — the LLM's Python
    output IS what BO scores against, not a closed pre-registered vocabulary.
    Finishes the M2 consumer swap the module docstring anticipated: BO no
    longer needs typed classes to know what its objective keys are.

    ``expected_targets`` maps each residual key to the numeric target value
    the user asked for (e.g. ``{"beta_x_match": 3.0}`` when the user typed
    "match beta_x = 3 m"). Populated by the template-composition path in
    :mod:`objectives_templates`; ``None`` for LLM-generated programs where
    the target lives inside the residual formula and is not recoverable
    without re-parsing the source. Consumed by the reporter (target-vs-actual
    rows) and the quality gate — replaces the typed-class ``.beta_x_m``,
    ``.chromaticity_x`` etc. field reads that the pre-refactor consumers used.
    """

    name: str
    source: str
    rationale: str = ""
    expected_keys: list[str] | None = None
    expected_targets: dict[str, float] | None = None


def extract_program_expected_keys(source: str) -> list[str] | None:
    """Extract residual keys from every ``return {…}`` in the ``objective``
    function's source, preserving first-seen insertion order across branches.

    Walks the AST of the top-level ``def objective(sim_output)`` function,
    finds every ``Return(Dict(keys=[Constant(str), …]))`` node (recursing
    into ``If``/``Try``/``With``/``For``/``While``/``Match``), and unions
    the string-literal keys. Non-literal keys (``return {name: v for name in
    cfg}``, ``return {**base, "extra": v}``) mark the extraction as
    incomplete and return ``None`` so the caller falls back to the runtime
    tier (dry-run and read the returned dict's keys).

    Returns ``None`` when:
      * The source doesn't parse.
      * No top-level ``objective`` function is defined.
      * The function has no dict-literal returns at all (e.g. only
        ``return None`` for infeasible-sentinel programs, or dynamic dict
        construction).
      * Any dict-literal return contains a non-string-Constant key.

    Never raises — caller can rely on ``None`` as the "unable to statically
    determine" signal.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    objective_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "objective":
            objective_fn = node
            break
    if objective_fn is None:
        return None
    keys_ordered: list[str] = []
    seen: set[str] = set()
    incomplete = False
    for node in ast.walk(objective_fn):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if not isinstance(node.value, ast.Dict):
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                incomplete = True
            continue
        for k in node.value.keys:
            if k is None:
                # Dict unpacking (**base) — can't enumerate statically.
                incomplete = True
                continue
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                if k.value not in seen:
                    seen.add(k.value)
                    keys_ordered.append(k.value)
            else:
                # f-string, expression, or non-str constant.
                incomplete = True
    if not keys_ordered:
        # No literal-dict returns found; either the program returns None
        # sentinels only, or every return dict was dynamic.
        return None
    if incomplete:
        return None
    return keys_ordered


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
        except TypeError, ValueError:
            logger.warning("Objective residual %r has non-numeric value %r", key, value)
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
    # Track emitted residual keys inline as source is built — matches
    # extract_program_expected_keys' output for this deterministic path
    # exactly, but avoids re-parsing the source we just generated.
    emitted_keys: list[str] = []
    scorable_emitted = False
    for obj in typed:
        if isinstance(obj, TwissMatch):
            if obj.beta_x_m is not None:
                lines.append(
                    f'    losses["beta_x_match"] = '
                    f"((out.beta_x_m - {obj.beta_x_m!r}) / {obj.beta_x_m!r}) ** 2"
                )
                emitted_keys.append("beta_x_match")
                scorable_emitted = True
            if obj.beta_y_m is not None:
                lines.append(
                    f'    losses["beta_y_match"] = '
                    f"((out.beta_y_m - {obj.beta_y_m!r}) / {obj.beta_y_m!r}) ** 2"
                )
                emitted_keys.append("beta_y_match")
                scorable_emitted = True
            if obj.alpha_x is not None:
                lines.append(
                    f'    losses["alpha_x_match"] = '
                    f"(out.alpha_x - {obj.alpha_x!r}) ** 2"
                )
                emitted_keys.append("alpha_x_match")
                scorable_emitted = True
            if obj.alpha_y is not None:
                lines.append(
                    f'    losses["alpha_y_match"] = '
                    f"(out.alpha_y - {obj.alpha_y!r}) ** 2"
                )
                emitted_keys.append("alpha_y_match")
                scorable_emitted = True
        elif isinstance(obj, MinimizeFinalBeta):
            planes = obj.planes or ["x", "y"]
            if "x" in planes:
                lines.append('    losses["final_beta_x"] = float(out.beta_x_m)')
                emitted_keys.append("final_beta_x")
                scorable_emitted = True
            if "y" in planes:
                lines.append('    losses["final_beta_y"] = float(out.beta_y_m)')
                emitted_keys.append("final_beta_y")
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
                emitted_keys.append("chrom_x_match")
                scorable_emitted = True
            if obj.chromaticity_y is not None:
                chrom_lines.append(
                    f"    if chrom.xi_y is not None:\n"
                    f'        losses["chrom_y_match"] = ('
                    f"(chrom.xi_y - {obj.chromaticity_y!r}) / "
                    f"max(abs({obj.chromaticity_y!r}), 0.1)) ** 2"
                )
                emitted_keys.append("chrom_y_match")
                scorable_emitted = True
        elif isinstance(obj, FreeTextObjective):
            # This branch fires when the LLM-writes-Python path failed and
            # we degraded to the deterministic regex fallback — that path
            # doesn't understand prose, so the whole user objective becomes
            # a note here. Widened from 100 to 400 chars so the rationale
            # message doesn't hide the second half of a typical accelerator
            # prompt (which routinely runs 200-300 chars with element
            # names, tolerances, and constraints). If this fires in
            # production it's usually a sign the LLM path is misconfigured
            # — check server log for the "LLM objective-program transform
            # failed" warning that immediately precedes it.
            notes.append(
                f"free-text objective not translated by regex fallback (LLM "
                f"path unavailable or errored): {obj.description[:400]}"
            )
    if not scorable_emitted:
        lines.extend(
            [
                '    losses["final_beta_x"] = float(out.beta_x_m)',
                '    losses["final_beta_y"] = float(out.beta_y_m)',
            ]
        )
        emitted_keys.extend(["final_beta_x", "final_beta_y"])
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
    rationale = (
        " · ".join(notes) if notes else "regex-derived from free-text objectives"
    )
    return ObjectiveProgram(
        name="regex_fallback",
        source=source,
        rationale=rationale,
        expected_keys=emitted_keys or None,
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
    "Transport lines use Cheetah. Matched periodic optics use Elegant. For transmission, "
    "read the actual survival counts. If a required measurement is unavailable return None.\n"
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
    "    sigma_tau_m  (rms bunch length in metres)\n"
    "    sigma_p  (relative momentum spread)\n"
    "    mu_x_m, mu_y_m  (trajectory centroid position)\n"
    "    emittance_x_normalized_m_rad, emittance_y_normalized_m_rad\n"
    "    num_particles_alive, r16_m (linear screen response dx/d(delta p/p) to entrance momentum).\n"
    "    Use r16_m for optical dispersion even for a monoenergetic input. Sample dispersion_x_m "
    "is ill-conditioned when the entrance momentum spread is negligible.\n"
    "    (plus every TwissPoint field)\n"
    "  sim_output.outgoing_beam is the tracked Cheetah ParticleBeam.\n"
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
    "  sim_output.outgoing_beam is the tracked Cheetah ParticleBeam.\n"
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
    "  - Import only stdlib + one or more of: `math`, `numpy`, `scipy`, "
    "`pandas`, `torch`. These are all available in the sandbox — Cheetah's "
    "field tensors interoperate with torch, per-element tables with pandas, "
    "and any vectorized residual (over an energy grid, a Pareto axis, or "
    "per-element data) belongs in numpy. Do NOT import anything else — the "
    "sandbox rejects unknown modules at compile time.\n"
    "  - Do not raise; if a required field is missing/nan, return a large positive "
    "residual (e.g. 1e6) OR return None to signal infeasibility to BO.\n"
    "  - Do not print, log, read files, spawn subprocesses, or attempt to "
    "reach anything outside the sim_output / chromaticity / imported-module "
    "surface.\n"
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
        # AST-extract the residual keys the program produces so downstream
        # code (build_optimization_problem) can use them as BO's objective
        # vocabulary directly, without needing a typed-class round-trip.
        # None when extraction fails; the fallback runtime tier
        # (program_covers_problem dry-run) can widen this later.
        expected_keys = extract_program_expected_keys(source)
        program = ObjectiveProgram(
            name="llm_generated",
            source=source,
            rationale=rationale,
            expected_keys=expected_keys,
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


# ---------------------------------------------------------------------------
# Unified entry point (commit B of the typed-objectives-removal refactor).
#
# ``render_objective_program`` replaces ``transform_objectives_regex``,
# ``transform_objectives``, ``transform_objectives_regex_to_program``, and
# ``transform_objectives_to_program`` — one function, one contract, five
# routing rules. Callers upstream (server, orchestrator) migrate to this in
# subsequent commits; nothing has been rewired yet so the four legacy
# transforms above still exist for now.
#
# The load-bearing revision from the adversarial verify pass: this function
# NEVER silently substitutes ``final_beta`` for a prompt the pipeline can't
# actually score. When it would have to (no template hit, no LLM), it raises
# :class:`ObjectivesUnprocessable` so ``_run_pipeline`` can surface a
# user-visible refusal event rather than optimizing β against a prompt about
# momentum resolution — the exact silent-swap bug this refactor is closing.
# ---------------------------------------------------------------------------


class ObjectivesUnprocessable(Exception):
    """Raised when :func:`render_objective_program` cannot produce a scorable
    :class:`ObjectiveProgram` for the given objectives.

    Distinguishes from the pre-refactor silent β-minimization fallback: this
    is a LOUD refusal that lets the pipeline surface an error to the user
    rather than optimizing something the user didn't ask for.

    ``untemplated`` names the objective strings that could not be turned into
    Python source (either because the templates missed them and the LLM path
    is unavailable, or because they contain inequality-constraint tokens the
    template library does not cover — see :func:`_looks_like_constraint`). The
    server surfaces this list in the refusal event so the user sees exactly
    which of their strings the pipeline couldn't handle.
    """

    def __init__(self, message: str, untemplated: list[str] | None = None):
        super().__init__(message)
        self.untemplated = list(untemplated) if untemplated else []


# Inequality / constraint vocabulary that flips the routing to "LLM
# mandatory." The user's directive plus the adversarial verify pass: if the
# prompt mentions a constraint the template library doesn't model (survival
# rate, beam size upper bound, emittance ceiling), we MUST go through the
# LLM — the template path can't emit constraint residuals and the caller
# should refuse to run rather than silently drop the constraint.
_CONSTRAINT_TOKENS = re.compile(
    r"(?:>=|<=|≥|≤|>\s|<\s|survival|transmiss|beam[\s_]*size|emittance\s*<)",
    re.IGNORECASE,
)


def _looks_like_constraint(objective: str) -> bool:
    """Heuristic: does this objective string mention an inequality constraint
    the template library can't score?

    Not a full parser — deliberately loose. False positives (e.g. the string
    "we want survival") are acceptable: they route to the LLM, which is
    equipped to handle either interpretation. False negatives (a constraint
    the heuristic misses) are the real risk; if a user's prompt patterns
    keep slipping through, widen the pattern above.
    """
    return _CONSTRAINT_TOKENS.search(objective) is not None


def render_objective_program(
    objectives: list[str],
    goal: str | None = None,
    config: LLMRuntimeConfig | None = None,
    completion_client: CompletionClient | None = None,
) -> ObjectiveProgram:
    """Turn free-text objectives into an :class:`ObjectiveProgram`.

    Routing rules (in evaluation order):

    1. **All strings empty** → :func:`assemble_final_beta_fallback` (no LLM).
    2. **Every non-empty string matches ≥1 template AND no constraint tokens**
       → :func:`assemble_from_matches` (no LLM). Fast, deterministic.
    3. **Constraint tokens present anywhere** → LLM required. If the LLM is
       unavailable, raise :class:`ObjectivesUnprocessable`. Prevents the
       "your survival constraint was silently dropped" pattern.
    4. **Some strings matched, others didn't (mixed match)** → LLM required
       so the full intent is preserved. If the LLM is unavailable, raise
       :class:`ObjectivesUnprocessable`. This is the mixed-match silent-loss
       fix from the adversarial verify pass: dropping the un-templated
       strings onto a rationale note that nobody reads is exactly the
       silent-swap pattern we're eliminating.
    5. **No template matched AND LLM available** → LLM-writes-Python path.
    6. **No template matched AND LLM unavailable** → raise
       :class:`ObjectivesUnprocessable`. This is the load-bearing fix:
       β minimization must not be the default when the pipeline can't parse
       the user's intent.

    ``goal`` is threaded into the LLM prompt when the LLM path fires; it's
    unused on the deterministic branches. ``config=None`` forces routing
    rules 1/2, and routes 3/4/5/6 to raise instead of calling the LLM —
    used by tests and by the deterministic-only ``_program_kwarg_for``
    coverage-fallback caller.
    """
    non_empty = [s for s in objectives if s.strip()]

    # Rule 1: empty input → deterministic final-β fallback.
    if not non_empty:
        assembled = assemble_final_beta_fallback(
            rationale="no objectives declared; minimizing final β"
        )
        return ObjectiveProgram(
            name="template_library",
            source=assembled.source,
            rationale="no objectives declared; minimizing final β",
            expected_keys=assembled.expected_keys,
            expected_targets=assembled.expected_targets,
        )

    matches = match_templates(non_empty)
    matched_indices = {m.source_index for m in matches}
    has_constraint = any(_looks_like_constraint(s) for s in non_empty)
    all_matched = len(matched_indices) == len(non_empty)

    # Rule 2: full-coverage template composition, no constraint tokens.
    if matches and all_matched and not has_constraint:
        # Rationale is a compact list of what got matched so the reporter
        # / user can see the composition without reading source.
        summary = " · ".join(
            f"{m.template.residual_key} → {m.target:g}" for m in matches
        )
        assembled = assemble_from_matches(matches, rationale=summary)
        return ObjectiveProgram(
            name="template_library",
            source=assembled.source,
            rationale=summary,
            expected_keys=assembled.expected_keys,
            expected_targets=assembled.expected_targets,
        )

    # Rules 3-6: LLM required. Enumerate the exact reason so the refusal
    # message is diagnostic, not generic.
    if has_constraint:
        reason = (
            "prompt contains an inequality constraint the template library "
            "cannot score deterministically"
        )
    elif matches and not all_matched:
        untemplated = [
            non_empty[i] for i in range(len(non_empty)) if i not in matched_indices
        ]
        reason = (
            f"prompt contains {len(untemplated)} free-text objective(s) alongside "
            f"template-matchable ones; the LLM must translate the whole list to "
            f"preserve intent"
        )
    else:
        reason = "prompt does not match any template — LLM required"

    if config is None:
        untemplated = [
            non_empty[i] for i in range(len(non_empty)) if i not in matched_indices
        ] or list(non_empty)
        raise ObjectivesUnprocessable(
            f"cannot render objective program: {reason}. Either configure an "
            f"LLM (set AAD_MODEL / AAD_API_KEY / AAD_API_BASE) or rewrite the "
            f"objective(s) in β/α/ξ terms the template library recognizes. "
            f"Untemplated strings: {untemplated!r}",
            untemplated=untemplated,
        )

    # Rule 3/4/5: LLM path. Build the user prompt inline (mirrors the
    # existing _build_user_prompt shape) so we don't need to synthesize a
    # ParsedRequirements just to reach the LLM. _build_user_prompt itself
    # is going away in commit H when the typed-class transforms delete.
    payload = {"goal": goal or "", "objectives": list(non_empty)}
    user_prompt = "Design goal + free-text objectives:\n" + json.dumps(
        payload, indent=2
    )
    memory_entries = load_memory()
    memory_block = format_memory_for_prompt(memory_entries)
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
        expected_keys = extract_program_expected_keys(source)
        program = ObjectiveProgram(
            name="llm_generated",
            source=source,
            rationale=rationale,
            expected_keys=expected_keys,
            # LLM programs bake targets INTO their residuals; we can't
            # recover them structurally without re-parsing so expected_targets
            # is None. The reporter falls back to a "target unknown" row for
            # LLM-authored residuals — see reporter changes in commit D.
            expected_targets=None,
        )
        # Compile once to catch AST / sandbox / missing-callable errors here
        # rather than at the first BO iteration.
        compile_objective_program(program)
    except (
        MissingDependencyError,
        ObjectivesUnprocessable,
    ):
        raise
    except Exception as exc:
        # LLM was reachable in principle but the actual call failed
        # (network, auth, malformed JSON, compile error). This is the
        # load-bearing refusal: we refuse to silently degrade, per the
        # adversarial verify pass. The caller (``_run_pipeline``) turns
        # this into a user-visible refusal event.
        raise ObjectivesUnprocessable(
            f"LLM objective-program generation failed ({exc}); refusing to "
            f"silently fall back to minimizing β. Untemplated objectives: "
            f"{non_empty!r}",
            untemplated=list(non_empty),
        ) from exc

    # Persist to the memory library for future reuse (best-effort).
    try:
        save_program(program.name, program.source)
    except OSError as exc:
        logger.warning("could not save objective program to memory: %s", exc)

    return program


def verify_program_sign_convention(
    program: ObjectiveProgram,
    seed_sim: Any,
) -> None:
    """Cheap smoke check: compile the program and evaluate it against the seed
    simulation. Raises :class:`ObjectivesUnprocessable` if the program's
    return isn't a non-empty dict of finite floats.

    Catches the failure modes that would let a broken LLM program silently
    reach BO:
      * Program raises at compile time (rejected by
        :func:`compile_objective_program` — surfaced here so the caller
        doesn't have to try/except twice).
      * Program returns ``None`` on the seed — infeasible from the start,
        BO has nothing to optimize against.
      * Program returns an empty dict — no residuals to score.
      * Program returns non-finite values (NaN / ±Inf) — Xopt can't handle.

    Note on scope: this is intentionally the SHAPE tier of verification.
    The perturbation-based sign-flip detection sold in the plan
    (evaluate on seed + variable ±10% perturbations, verify residuals
    move in the direction the rationale claims) needs a simulator callable
    the program can re-evaluate against; that gets wired in when the
    server pipeline migrates in commit F/G. For now the shape check alone
    catches the most common LLM regression (`return None` sentinel).
    """
    try:
        fn = compile_objective_program(program)
    except Exception as exc:
        raise ObjectivesUnprocessable(
            f"objective program failed to compile: {exc}",
            untemplated=[program.name],
        ) from exc
    result = run_objective_program(fn, seed_sim)
    if result is None:
        raise ObjectivesUnprocessable(
            f"objective program {program.name!r} returned None on the seed "
            f"simulation — infeasible from the start, BO cannot optimize. "
            f"Rationale was: {program.rationale!r}",
            untemplated=[program.name],
        )
    if not result:
        raise ObjectivesUnprocessable(
            f"objective program {program.name!r} returned an empty dict — no "
            f"residuals to score.",
            untemplated=[program.name],
        )
    # ``run_objective_program`` already filters non-finite floats and returns
    # None if any residual is bad, so we don't need a second finiteness check.
    # Reaching here means: program compiles, runs on the seed, returns a
    # non-empty dict of finite floats. Ready for BO.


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
