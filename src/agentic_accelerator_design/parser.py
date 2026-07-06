"""LiteLLM-backed natural-language requirement parser."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import ParsedRequirements
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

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
    "run). Set 'incoming' to exactly one of three shapes: "
    '{"kind": "described", "beam": {…BeamInput fields…}} when the user '
    "describes the incoming beam in natural language (particle, energy, "
    "Twiss, emittances); "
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
    "from {drift, quadrupole, sextupole, octupole, dipole, solenoid, cavity, "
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
    "Return ONLY a JSON object — no markdown fences, no commentary."
)


def parse_requirements(
    prompt: str,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> ParsedRequirements:
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(prompt)},
        ],
    )
    text = _response_text(response)
    data = _extract_json(text)
    return ParsedRequirements.model_validate(data)


def _build_user_prompt(prompt: str) -> str:
    schema = ParsedRequirements.model_json_schema()
    return (
        "Schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Design request:\n"
        f"{prompt}"
    )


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
