"""LiteLLM-backed natural-language requirement parser."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Literal

from .config import LLMRuntimeConfig
from .models import ParsedRequirements
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

_SYSTEM_PROMPT = (
    "You parse natural-language particle accelerator design requests into "
    "structured JSON conforming to the provided JSON Schema. Use reasonable "
    "defaults for unspecified values. The 'target' block is optional — omit "
    "it (or set it to null) when the user does not name specific target Twiss "
    "values. Put extra context that doesn't fit structured fields into the "
    "three notes channels: 'notes.beam' for incoming-beam details, "
    "'notes.lattice' for topology, available space, magnet inventory, or "
    "mechanical constraints, and 'notes.goal' for what success looks like "
    "(e.g. 'minimize horizontal emittance growth', 'maximize transmission'). "
    "Set 'objective' to a short phrase summarizing the goal. If the user "
    "names a count of optimization trials / evaluations / iterations / loops "
    "(e.g. 'run 50 trials', '30 iterations', 'optimize for 100 evaluations'), "
    "set 'optimization_budget' to that integer (minimum 4); otherwise leave it null and "
    "the system will choose. "
    "CHROMATICITY TARGETS — if the user mentions chromaticity correction, "
    "sextupole correction, off-momentum stability, or asks for a chromaticity "
    "value, set 'target.chromaticity_x' and/or 'target.chromaticity_y' to "
    "the requested numeric values (commonly 0.0 for full correction). Leave "
    "them null when the user doesn't ask about chromaticity. "
    "LATTICE TOPOLOGY — set 'lattice_topology' to 'ring' for closed-orbit "
    "systems (storage ring, synchrotron, collider, periodic cell, recirculating "
    "linac); to 'transport' for one-pass systems (transfer line, beamline, "
    "linac, injection, extraction); to 'unknown' only when the request is "
    "genuinely ambiguous about whether the beam closes back on itself. "
    "Default to 'transport' if the user simply names a beamline without "
    "saying it's periodic; default to 'ring' if they say 'cell' or 'periodic' "
    "even once. "
    "Return ONLY a JSON object — no markdown fences, "
    "no commentary."
)


_RING_KEYWORDS = (
    "ring",
    "periodic",
    "storage",
    "synchrotron",
    "collider",
    "closed orbit",
    "one-turn",
    "recirculat",  # matches recirculate, recirculating
    "arc cell",
    "fodo cell",
)

_TRANSPORT_KEYWORDS = (
    "transport",
    "transfer line",
    "beamline",
    "beam line",
    "linac",
    "one-pass",
    "injection",
    "extraction",
    "transferline",
)


def infer_lattice_topology(
    parsed: ParsedRequirements,
) -> Literal["ring", "transport"]:
    """Keyword-scan fallback when the LLM left lattice_topology='unknown'.

    Default is 'transport' — it's the safer assumption (the transport-mode
    chromaticity metric is well-defined on any lattice, while ring-mode
    only makes sense for a periodic cell)."""
    parts = [
        parsed.objective or "",
        parsed.summary or "",
        parsed.notes.lattice if parsed.notes else "",
        parsed.notes.goal if parsed.notes else "",
    ]
    text = " ".join(p for p in parts if p).lower()
    if not text:
        return "transport"
    ring_hits = sum(1 for kw in _RING_KEYWORDS if kw in text)
    transport_hits = sum(1 for kw in _TRANSPORT_KEYWORDS if kw in text)
    if ring_hits > transport_hits:
        return "ring"
    return "transport"


def parse_requirements(
    prompt: str,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> ParsedRequirements:
    """Parse a natural-language prompt into ParsedRequirements via LiteLLM."""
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
    parsed = ParsedRequirements.model_validate(data)
    if parsed.lattice_topology == "unknown":
        parsed = parsed.model_copy(
            update={"lattice_topology": infer_lattice_topology(parsed)}
        )
    return parsed


def _build_user_prompt(prompt: str) -> str:
    schema = ParsedRequirements.model_json_schema()
    return (
        "Schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Design request:\n"
        f"{prompt}"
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
            "Requirement parsing requires `litellm`; run `uv sync`."
        ) from exc
    return completion
