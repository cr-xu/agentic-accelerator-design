"""LLM-backed Markdown reporting."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import (
    LatticeDesign,
    OptimizationResult,
    ParsedRequirements,
    ReportOutput,
    ResultRecord,
    SimulationResult,
)
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

_V2_SYSTEM_PROMPT = (
    "You write concise summary reports for accelerator-lattice design runs. "
    "Return ONLY a JSON object with two fields: "
    "'name' — a short label (≤80 chars) for a list of past runs "
    "(e.g. 'FODO match β=3m, 1 GeV e⁻'); and "
    "'report' — a short Markdown body (3-6 paragraphs) summarizing what the "
    "user asked for, the lattice the planner produced, how the optimizer "
    "converged, and what the tuned design achieves. Use ## headings sparingly. "
    "Do not include secrets, API keys, or environment values. No markdown "
    "fences around the outer JSON."
)


def generate_report(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    optimization: OptimizationResult | None,
    tuned_simulation: SimulationResult | None,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
) -> ReportOutput:
    """Return {name, report} for the pipeline's Results card via the LLM."""
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _V2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_v2_prompt(
                    requirements, lattice, simulation, optimization, tuned_simulation
                ),
            },
        ],
    )
    text = _response_text(response).strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0].strip()
    return ReportOutput.model_validate(json.loads(text))


def _build_v2_prompt(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    optimization: OptimizationResult | None,
    tuned_simulation: SimulationResult | None,
) -> str:
    parts = [
        "Requirements:\n" + requirements.model_dump_json(indent=2),
        "Lattice:\n" + lattice.model_dump_json(indent=2),
        f"Initial simulation status: {simulation.status}; "
        f"outgoing β_x={simulation.outgoing.beta_x_m:.3g} m, "
        f"β_y={simulation.outgoing.beta_y_m:.3g} m.",
    ]
    if optimization is not None:
        parts.append(
            f"Optimization status: {optimization.status}; "
            f"initial loss {optimization.initial_loss}; "
            f"best loss {optimization.best_loss} after "
            f"{optimization.total_iterations} evaluations; "
            f"best params {optimization.best_params}."
        )
    if tuned_simulation is not None:
        parts.append(
            f"Tuned simulation outgoing β_x={tuned_simulation.outgoing.beta_x_m:.3g} m, "
            f"β_y={tuned_simulation.outgoing.beta_y_m:.3g} m."
        )
    return "\n\n".join(parts)


class LiteLLMReporter:
    """Generate a concise report from a result record using LiteLLM."""

    def __init__(self, completion_client: CompletionClient | None = None):
        self._completion_client = completion_client

    def generate(self, result: ResultRecord, config: LLMRuntimeConfig) -> str:
        client = self._completion_client or _load_litellm_completion()
        response = client(
            model=config.litellm_model,
            api_key=config.api_key,
            api_base=str(config.api_base),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write concise accelerator optimization reports in "
                        "Markdown. Do not include secrets or environment values. "
                        "Only describe artifacts from the provided artifact list."
                    ),
                },
                {
                    "role": "user",
                    "content": _build_prompt(result),
                },
            ],
        )
        return _response_text(response)


def _load_litellm_completion() -> CompletionClient:
    try:
        from litellm import completion
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise MissingDependencyError(
            "LLM reporting requires `litellm`; run `uv sync`."
        ) from exc
    return completion


def _build_prompt(result: ResultRecord) -> str:
    return (
        "Summarize this fixed-FODO Twiss beta matching run.\n\n"
        f"Status: {result.status}\n"
        f"Initial loss: {result.initial_loss}\n"
        f"Best loss: {result.best_loss}\n"
        f"Best parameters: {result.best_parameters}\n"
        f"Final beta: {result.final_beta}\n"
        f"Artifact names: {sorted(result.artifacts)}\n"
    )


def _response_text(response: Any) -> str:
    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return message["content"]
    return message.content
