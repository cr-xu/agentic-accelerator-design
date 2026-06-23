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
    SparseVerdict,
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
    "If a sparse pre-eval verdict says the lattice is infeasible, the report "
    "should explain that the design couldn't reach the goal, summarize the "
    "verdict's reason, and recommend a specific topology change to try next "
    "(no optimization results to discuss). "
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
    sparse_verdict: SparseVerdict | None = None,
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
                    requirements,
                    lattice,
                    simulation,
                    optimization,
                    tuned_simulation,
                    sparse_verdict,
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
    sparse_verdict: SparseVerdict | None = None,
) -> str:
    parts = [
        "Requirements:\n" + requirements.model_dump_json(indent=2),
        "Lattice:\n" + lattice.model_dump_json(indent=2),
        f"Initial simulation status: {simulation.status}; "
        f"outgoing β_x={simulation.outgoing.beta_x_m:.3g} m, "
        f"β_y={simulation.outgoing.beta_y_m:.3g} m.",
    ]
    if sparse_verdict is not None:
        parts.append(
            f"Sparse pre-eval verdict: feasible={sparse_verdict.feasible}, "
            f"confidence={sparse_verdict.confidence}. "
            f"Reason: {sparse_verdict.reason}"
        )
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


_SPARSE_VERDICT_SYSTEM_PROMPT = (
    "You judge whether a particle accelerator lattice can be optimized to satisfy "
    "the user's target/objective, based on a sparse pre-evaluation pass of a few "
    "quick Xopt evaluations. Return ONLY a JSON object with: "
    "'feasible' (bool), 'reason' (≤600 chars, 1-3 short sentences, physics-informed), "
    "'confidence' ('low' / 'medium' / 'high'), and 'should_retry' (bool). "
    "Mark feasible=true when EITHER the loss dropped meaningfully during the sparse "
    "pass (the design responds to tuning) OR the loss is already near zero (the "
    "design is already at target). Mark feasible=false when the loss stayed flat AND "
    "is far from the target — the topology cannot reach the goal with the available "
    "knobs no matter how the optimizer searches. If infeasible, suggest a specific "
    "topology change the planner could try (add a Q triplet, swap focusing polarity, "
    "add sextupoles for chromaticity, lengthen drifts, etc.). "
    "should_retry tells the outer loop whether to ask the planner for ANOTHER "
    "design after this one — independent of feasibility. The outer loop ALWAYS "
    "keeps the lowest-loss attempt as the winner; you cannot make things worse "
    "by stopping early, only by burning LLM calls on diminishing returns. "
    "Use should_retry as follows: "
    "(1) when feasible=true, DEFAULT to should_retry=FALSE. Accept the design "
    "and move on. Only set should_retry=true when ALL THREE of the following "
    "are true: "
    "  (a) the loss is FAR from target — for a normalized target-match "
    "      objective this means loss > ~0.5 (i.e. β or α off by ≥50%); "
    "      for a minimize_final_beta_sum objective, the sum is well above the "
    "      target value. Marginal losses (0.01 - 0.5) do NOT warrant a retry. "
    "  (b) the topology has CLEAR structural slack — e.g. a single doublet "
    "      where the requirements obviously need a triplet, a missing symmetry "
    "      where the boundary conditions demand it, no waist-control element "
    "      where one is needed. 'Could be slightly tweaked' is not slack. "
    "  (c) you can articulate ONE SPECIFIC, NAMED topology change that has a "
    "      HIGH chance of cutting the loss in half or better — and your "
    "      'reason' field MUST name it explicitly (e.g. 'try a symmetric "
    "      triplet with QD1=QD3'). Vague 'maybe a different topology' is not "
    "      sufficient. "
    "After 3-4 retries on a single prompt, the marginal benefit of another "
    "attempt approaches zero — strongly prefer should_retry=false past that "
    "point even if all three conditions hold. "
    "(2) when feasible=false, set should_retry=true (the usual case) so the "
    "planner can try again. Set should_retry=false ONLY when the user's "
    "requirements are fundamentally unsatisfiable with the available physics "
    "(e.g. asking for β=0.01 m with only a corrector, asking to bend a beam "
    "without dipoles, mutually-incompatible Twiss + length constraints). "
    "Be honest — should_retry=false ends the run, so use it sparingly. "
    "No markdown fences."
)


def judge_sparse_eval(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    sparse_result: OptimizationResult,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    attempt_index: int | None = None,
    max_attempts: int | None = None,
) -> SparseVerdict:
    """LLM verdict on whether the sparse pre-eval shows a tunable lattice.

    When `attempt_index` and `max_attempts` are provided, the user prompt
    includes them so the LLM can self-throttle as the retry budget burns down.
    """
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _SPARSE_VERDICT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_sparse_verdict_prompt(
                    requirements,
                    lattice,
                    sparse_result,
                    attempt_index=attempt_index,
                    max_attempts=max_attempts,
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
    return SparseVerdict.model_validate(json.loads(text))


def _build_sparse_verdict_prompt(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    sparse_result: OptimizationResult,
    attempt_index: int | None = None,
    max_attempts: int | None = None,
) -> str:
    loss_trace = [it.loss for it in sparse_result.iterations]
    parts = []
    if attempt_index is not None and max_attempts is not None:
        used = attempt_index
        remaining = max_attempts - attempt_index
        parts.append(
            f"RETRY BUDGET — this is attempt {attempt_index} of {max_attempts} "
            f"({used} used, {remaining} remaining). When the budget is largely "
            f"intact (early attempts), bias toward exploration on borderline "
            f"cases. When few attempts remain (or when 3+ attempts have already "
            f"run on this prompt), bias toward accepting the current design — "
            f"diminishing returns kick in fast and the winner is preserved "
            f"regardless of when you stop."
        )
    parts.extend(
        [
            "Requirements:\n" + requirements.model_dump_json(indent=2),
            "Lattice:\n" + lattice.model_dump_json(indent=2),
            f"Sparse pre-eval pass — {len(loss_trace)} evaluations.\n"
            f"Loss trace (iter 0 = planner's initial): {loss_trace}\n"
            f"Initial loss: {sparse_result.initial_loss}\n"
            f"Best loss so far: {sparse_result.best_loss}\n"
            f"Best params found: {sparse_result.best_params}",
        ]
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
