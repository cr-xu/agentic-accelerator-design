"""LiteLLM-backed natural-language requirement parser."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import BeamInput, LatticeDesign, ParsedRequirements
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

# Anthropic (and providers that front it, e.g. ARGO) require `stream=True`
# once a request's max_tokens is large enough that the response could take
# longer than 10 minutes. Parsed requirements are a small JSON object, so
# capping well under that threshold avoids streaming support entirely.
_MAX_RESPONSE_TOKENS = 4096

_SYSTEM_PROMPT = (
    "You parse natural-language particle accelerator design requests into "
    "structured JSON conforming to the provided JSON Schema. The schema is "
    "deliberately loose — free-text lists carry the user's intent and a "
    "downstream transformation step maps them to typed optimizer/planner "
    "objects. That means you should stay close to the user's own phrasing "
    "instead of forcing everything into a rigid structure. "
    "REQUIRED FIELDS — set 'goal' to a one-sentence natural-language "
    "description of what the user wants to design (do not compress or "
    "editorialize; the downstream LLM reads this to reason about the whole "
    "run). Set 'incoming' to exactly one of four shapes: "
    '{"kind": "described", "beam": {…BeamInput fields…}} when the user '
    "describes the incoming beam in natural language (particle, energy, "
    "Twiss, emittances); "
    'use {"kind":"gaussian_profile", ...} for Gaussian spatial profiles without '
    "entrance Twiss. Keep unknown species, kinetic energy and divergences null. "
    "Use rms_radius_m for RMS radius sqrt(<x²+y²>), sigma_x_m and sigma_y_m "
    "for per-plane RMS sizes. Convert an RMS duration to bunch_length_m = c * sigma_t. "
    "Record any ambiguous width conventions in notes.beam. "
    '{"kind": "file", "path": "…"} when the user names a beam '
    "distribution file already on disk; or "
    '{"kind": "periodic"} when the user asks for a matched periodic '
    "solution (ring cell, closed transport) rather than tracking a specific "
    "incoming beam. "
    "LOOSE LISTS — 'objectives', 'constraints', and 'available_elements' are "
    "each a JSON array of strings. Populate them ONLY when the user names "
    "the corresponding thing; otherwise leave them as empty arrays [] and "
    "the downstream fallback handles the default (minimize final β). "
    "'objectives' — each entry is one measurable goal in the user's own "
    "words (e.g. 'match beta_x = 3.0 m at exit', 'correct chromaticity_x = "
    "0.0', 'minimize horizontal emittance growth', 'just get the beam "
    "through'). Split multiple goals into multiple entries; do not merge. "
    "'constraints' — each entry is one structural rule (e.g. 'exactly 2 "
    "quadrupoles', 'no dipoles', 'FODO topology', 'total length < 5 m'). "
    "'available_elements' — bare kind names the planner may use, taken "
    "from {drift, quadrupole, sextupole, octupole, dipole, solenoid, cavity, transverse_deflecting_cavity, "
    "hcor, vcor, monitor, marker}. Leave [] when the user did not restrict "
    "what magnets are allowed. "
    "'notes' is a three-channel free-text bundle for context that doesn't "
    "belong in any list ('notes.beam' for incoming-beam prose that didn't "
    "fit BeamInput, 'notes.goal' for the success criterion in the user's "
    "own words). "
    "'optimization_budget' — if the user names a count of optimization "
    "trials / evaluations / iterations (e.g. 'run 50 trials', '100 "
    "evaluations'), set it to that integer (minimum 4); otherwise leave null "
    "and the system will pick. "
    "Set tunable_element_kinds to the named kinds when the user specifies which magnets to optimize. "
    "Keep that selection separate from the available hardware. Leave it empty otherwise. "
    "An uploaded lattice supplies the initial design. Only describe topology as fixed if the user explicitly requests it. "
    "For an uploaded lattice, identify requested magnet kinds absent from the selected line in notes.lattice. "
    "FILE CONTEXT — the user's request may also include an 'Incoming "
    "beam (from uploaded file)' and/or 'Lattice (from uploaded file)' section "
    "with pre-parsed physics context. When present, USE THEM: "
    'When a beam file is supplied, emit `incoming` as {"kind": "described", "beam": '
    "{…}} populated from the beam-file summary (particle, energy_eV, "
    "twiss_x, twiss_y, emittance_x_normalized_m_rad, "
    "emittance_y_normalized_m_rad, energy_spread if given). The uploaded "
    "beam is authoritative — never invent a placeholder or ignore the "
    "summary. Use the uploaded lattice and beam as context for the requested "
    "observables. Preserve each stated objective, location, unit and tolerance. "
    "When files are supplied without a stated goal, describe the input and leave "
    "the objective list empty for review. "
    "Return ONLY a JSON object — no markdown fences, no commentary."
)


def parse_requirements(
    prompt: str,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    beam_summary: str | None = None,
    lattice_summary: str | None = None,
) -> ParsedRequirements:
    """Parse the user's design request into ParsedRequirements.

    ``beam_summary`` and ``lattice_summary`` carry physicist-readable digests
    of any uploaded files, built by :func:`build_beam_summary` and
    :func:`build_lattice_summary`. Either can be ``None``. When present,
    both slots are added to the LLM user prompt with clear framing and the
    system prompt (FILE CONTEXT paragraph) tells the LLM how to use them —
    synthesize a plausible goal when the typed prompt is empty, honor the
    typed prompt when it's specific, and always populate ``incoming``
    from the beam-file summary rather than inventing a placeholder.
    """
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        max_tokens=_MAX_RESPONSE_TOKENS,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_user_prompt(
                    prompt,
                    beam_summary=beam_summary,
                    lattice_summary=lattice_summary,
                ),
            },
        ],
    )
    text = _response_text(response)
    data = _extract_json(text)
    return ParsedRequirements.model_validate(data)


def _build_user_prompt(
    prompt: str,
    beam_summary: str | None = None,
    lattice_summary: str | None = None,
) -> str:
    schema = ParsedRequirements.model_json_schema()
    parts = [
        "Schema:",
        json.dumps(schema, indent=2),
        "",
    ]
    if beam_summary:
        parts.append("Incoming beam (from uploaded file):")
        parts.append(beam_summary)
        parts.append("")
    if lattice_summary:
        parts.append("Lattice (from uploaded file):")
        parts.append(lattice_summary)
        parts.append("")
    parts.append("Design request:")
    parts.append(
        prompt
        if prompt.strip()
        else "(no typed prompt — synthesize a goal from the file context above per the system prompt's FILE CONTEXT guidance)"
    )
    return "\n".join(parts)


def build_beam_summary(beam: BeamInput) -> str:
    """One-paragraph physicist-readable digest of a BeamInput.

    Used by the server to build the ``beam_summary`` kwarg for
    :func:`parse_requirements` when the user uploaded a beam file. The
    format is deliberately dense and unit-labeled — every field the LLM
    needs to reason about matching / transport goals is here.
    """
    energy_gev = beam.energy_eV / 1.0e9
    lines = [
        f"Particle: {beam.particle} at {beam.energy_eV:.4g} eV "
        f"({energy_gev:.4g} GeV).",
        f"Twiss (entrance): β_x={beam.twiss_x.beta_m:.4g} m, "
        f"α_x={beam.twiss_x.alpha:.4g}, "
        f"η_x={beam.twiss_x.dispersion_m:.4g} m; "
        f"β_y={beam.twiss_y.beta_m:.4g} m, "
        f"α_y={beam.twiss_y.alpha:.4g}, "
        f"η_y={beam.twiss_y.dispersion_m:.4g} m.",
        f"Normalized emittance: ε_x={beam.emittance_x_normalized_m_rad:.4g} "
        f"m·rad, ε_y={beam.emittance_y_normalized_m_rad:.4g} m·rad.",
    ]
    if beam.energy_spread:
        lines.append(f"Energy spread: σ_E/E = {beam.energy_spread:.4g}.")
    if beam.bunch_charge_C is not None:
        lines.append(f"Bunch charge: {beam.bunch_charge_C:.4g} C.")
    if beam.bunch_length_m is not None:
        lines.append(f"Bunch length: {beam.bunch_length_m:.4g} m.")
    return " ".join(lines)


def build_lattice_summary(lattice: LatticeDesign) -> str:
    """One-paragraph physicist-readable digest of a LatticeDesign.

    Cites element-kind counts, total length, and topology markers the LLM
    can use to reason about the intended goal — chicane vs achromat vs
    ring vs spectrometer vs plain transport. Deliberately does NOT prescribe
    the goal here (that's the LLM's job given the summary); this text only
    surfaces the raw shape.
    """
    kinds = [el.kind for el in lattice.elements]
    counts = Counter(kinds)
    total_length = sum(getattr(el, "length_m", 0.0) for el in lattice.elements)
    parts = [f"Lattice `{lattice.name}`: {len(lattice.elements)} elements."]
    if counts:
        parts.append(
            "Element mix: "
            + ", ".join(
                f"{n} {kind}{'s' if n != 1 else ''}"
                for kind, n in sorted(counts.items())
            )
            + "."
        )
    parts.append(f"Total length: {total_length:.4g} m.")
    dipoles = [el for el in lattice.elements if el.kind == "dipole"]
    if dipoles:
        bend_sum = sum(getattr(el, "bend_angle_rad", 0.0) for el in dipoles)
        parts.append(
            f"Dipoles: {len(dipoles)} bend(s), sum bend_angle_rad = "
            f"{bend_sum:.4g} rad."
        )
        # Topology hints keyed on bend geometry — the LLM will use these
        # to pick a physics goal (chicane / achromat / ring / etc.).
        angles = [getattr(el, "bend_angle_rad", 0.0) for el in dipoles]
        if len(dipoles) == 4 and _is_chicane_pattern(angles):
            parts.append(
                "Topology hint: 4-bend chicane pattern (+θ, −θ, −θ, +θ) — "
                "suitable for R_56 bunch compression."
            )
        elif abs(bend_sum) < 1e-6 and len(dipoles) >= 2:
            parts.append(
                "Topology hint: net-zero bend angle — likely achromat / "
                "dispersion-suppressor topology."
            )
        elif abs(bend_sum - 2 * 3.141592653589793) < 0.1:
            parts.append("Topology hint: bend sum ≈ 2π — closed ring / periodic cell.")
        elif len(dipoles) == 1:
            parts.append(
                "Topology hint: single dipole — likely spectrometer or " "arc segment."
            )
    else:
        parts.append(
            "Topology hint: no dipoles — linear transport line "
            "(β-matching only; no dispersion or chromaticity physics)."
        )
    return " ".join(parts)


def _is_chicane_pattern(angles: list[float]) -> bool:
    """Loose check for the 4-bend (+θ, −θ, −θ, +θ) chicane signature.

    Real chicanes have small tolerance for asymmetry; require the four
    signs to alternate + − − + and the magnitudes to be within 20% of
    each other. Called from :func:`build_lattice_summary`.
    """
    if len(angles) != 4:
        return False
    signs = [1 if a > 0 else -1 if a < 0 else 0 for a in angles]
    if signs != [1, -1, -1, 1]:
        return False
    mags = [abs(a) for a in angles]
    if not all(mags):
        return False
    return max(mags) / min(mags) < 1.2


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0].strip()
    return json.loads(text)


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
            "Requirement parsing requires `litellm`; run `uv sync`."
        ) from exc
    return completion
