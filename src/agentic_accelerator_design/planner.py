"""LiteLLM-backed lattice design planner."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import LatticeDesign, ParsedRequirements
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
    "Return ONLY a JSON object — no markdown fences, no commentary."
)


def design_lattice(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> LatticeDesign:
    """Generate a validated LatticeDesign from parsed requirements via LiteLLM."""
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
