"""LiteLLM-backed lattice design planner."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import LatticeDesign, ParsedRequirements, RetryAttempt
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

_SYSTEM_PROMPT = (
    "You design particle accelerator lattices. Given parsed design "
    "requirements, produce a LatticeDesign JSON object conforming to the "
    "provided JSON Schema. The 'target' block may be absent — in that case "
    "treat 'notes.goal' and 'objective' as the success criterion (e.g. "
    "minimize emittance growth) and choose a topology that lets a downstream "
    "optimizer pursue it. Read 'notes.lattice' for type hints, available "
    "space, magnet inventory, and mechanical constraints. Each element is "
    "tagged with a 'kind' discriminator (drift, quadrupole, sextupole, "
    "octupole, dipole, solenoid, cavity, hcor, vcor, monitor, marker). "
    "Magnet strengths may be expressed in either normalized or physical "
    "units — populate exactly one of each pair: "
    "Quadrupole.k1_1_per_m2 OR Quadrupole.gradient_T_per_m; "
    "Sextupole.k2_1_per_m3 OR Sextupole.gradient2_T_per_m2; "
    "Octupole.k3_1_per_m4 OR Octupole.gradient3_T_per_m3; "
    "Dipole.bend_angle_rad OR Dipole.field_T; "
    "Solenoid.k_1_per_m OR Solenoid.field_T (axial B_z); "
    "HorizontalCorrector / VerticalCorrector .angle_rad OR .field_integral_T_m. "
    "Use the physical form when the user's prompt names a magnetic field or "
    "gradient; otherwise emit the normalized form. Use SI units throughout. "
    "TUNABILITY — Quadrupoles, Sextupoles, Solenoids, and Correctors are tuned "
    "by default: if you do not emit bounds, the optimizer derives a "
    "physics-conservative range from beam rigidity (Bρ = E/c) and nominal "
    "hardware ceilings (e.g. ±30 T/m for a quad gradient). Emit explicit "
    "'<field>_min' / '<field>_max' only when physics or hardware motivates a "
    "tighter or asymmetric range — polarity preservation (e.g. both min and max "
    "positive to keep a focusing quad focusing), a known saturation limit, a "
    "mechanical or power-supply constraint mentioned in notes.lattice, or an "
    "explicit user instruction. Dipoles (bend_angle_rad) and Cavities "
    "(voltage_V, phase_rad) have NO physics default — they are tuned only if "
    "you emit both min and max for that field; otherwise they stay fixed. "
    "Bound fields per kind: Quadrupole.k1_1_per_m2 (k1_1_per_m2_min, _max); "
    "Sextupole.k2_1_per_m3 (k2_1_per_m3_min, _max); Solenoid.k_1_per_m "
    "(k_1_per_m_min, _max); Dipole.bend_angle_rad (bend_angle_rad_min, _max); "
    "HorizontalCorrector/VerticalCorrector.angle_rad (angle_rad_min, _max); "
    "Cavity.voltage_V (voltage_V_min, _max) and Cavity.phase_rad (phase_rad_min, _max). "
    "Any initial value you set must lie inside any bounds you emit. "
    "Return ONLY a JSON object — no markdown fences, no commentary."
)


def design_lattice(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    prior_attempts: list[RetryAttempt] | None = None,
) -> LatticeDesign:
    """Generate a validated LatticeDesign from parsed requirements via LiteLLM.

    When `prior_attempts` is non-empty, the user prompt also includes each
    failed attempt and its failure reason, and instructs the model to produce
    a meaningfully different topology rather than tweaking strengths."""
    client = completion_client or _load_litellm_completion()
    user_prompt = (
        _build_retry_prompt(requirements, prior_attempts)
        if prior_attempts
        else _build_user_prompt(requirements)
    )
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = _response_text(response)
    data = _extract_json(text)
    return LatticeDesign.model_validate(data)


def _build_user_prompt(requirements: ParsedRequirements) -> str:
    schema = LatticeDesign.model_json_schema()
    return (
        "Schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Requirements:\n"
        f"{requirements.model_dump_json(indent=2)}"
    )


def _build_retry_prompt(
    requirements: ParsedRequirements, prior_attempts: list[RetryAttempt]
) -> str:
    parts = [_build_user_prompt(requirements), "\nPRIOR ATTEMPTS THAT FAILED:"]
    for attempt in prior_attempts:
        parts.append(
            f"\nAttempt {attempt.attempt_index} "
            f"(sim_status={attempt.sim_status}):"
            f"\n  Lattice: {attempt.lattice.model_dump_json()}"
            f"\n  Failure reason: {attempt.verdict_reason}"
        )
    parts.append(
        "\nProduce a NEW LatticeDesign that addresses the failure(s) above. "
        "Make meaningful topology changes (different element kinds, different "
        "counts, different ordering, different drift lengths, different "
        "polarities) — do NOT just resubmit a near-identical lattice with "
        "tweaked strengths, since the optimizer already tries that space."
    )
    return "\n".join(parts)


def _extract_json(text: str) -> dict:
    """Strip optional ```json fences and parse the rest as JSON."""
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
            "Lattice design requires `litellm`; run `uv sync`."
        ) from exc
    return completion
