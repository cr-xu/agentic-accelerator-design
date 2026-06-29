"""LLM-backed Markdown reporting."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from .chromaticity import Chromaticity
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
    chromaticity: Chromaticity | None = None,
) -> ReportOutput:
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
                    chromaticity,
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
    chromaticity: Chromaticity | None = None,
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
        if optimization.best_losses and optimization.initial_losses:
            lines = ["Per-objective residuals (initial → recommended):"]
            for name in optimization.objective_names:
                init_v = optimization.initial_losses.get(name)
                best_v = optimization.best_losses.get(name)
                if init_v is None or best_v is None:
                    continue
                lines.append(f"  {name}: {init_v:.3g} → {best_v:.3g}")
            lines.append(
                f"Pareto front: {len(optimization.pareto_front)} non-dominated "
                "point(s); recommended point picked by L∞ (Chebyshev) distance "
                "to the ideal-zero point."
            )
            parts.append("\n".join(lines))
    if tuned_simulation is not None:
        parts.append(
            f"Tuned simulation outgoing β_x={tuned_simulation.outgoing.beta_x_m:.3g} m, "
            f"β_y={tuned_simulation.outgoing.beta_y_m:.3g} m."
        )
    if chromaticity is not None:
        if chromaticity.well_defined:
            parts.append(
                f"Chromaticity (ξ = dν/dδ): "
                f"ξ_x={chromaticity.xi_x:+.3g}, ξ_y={chromaticity.xi_y:+.3g}."
            )
        else:
            parts.append(
                "Chromaticity: undefined "
                "(Twiss propagation failed — lattice is unstable)."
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
    "design after this one — independent of feasibility. "
    "IMPORTANT: the outer loop ALWAYS keeps the lowest-loss attempt as the "
    "winner; if a retry produces a worse design, the prior one stays. That "
    "means exploration has no downside cost when there's real upside, and you "
    "should lean toward exploration. Use should_retry as follows: "
    "(1) when feasible=true, prefer should_retry=true whenever ANY of: "
    "  (a) the loss is still moderate-to-high (anything beyond ~0.05 for a "
    "      normalized target-match objective means β/α are still ≥20% off — "
    "      a different topology might cut that materially); "
    "  (b) the planner's first guess looks topology-constrained (e.g. a FODO "
    "      when a triplet might match more cleanly, or just enough quads to "
    "      match β but no slack for α, or no symmetry where the design wants "
    "      symmetry); "
    "  (c) you can articulate a SPECIFIC topology change (different element "
    "      kinds, different counts, different ordering, different drift "
    "      spacing) that has a real chance of producing a meaningfully lower "
    "      loss — and your 'reason' field should name it explicitly. "
    "Set should_retry=false on a feasible verdict ONLY when the design is "
    "near-target (loss < ~0.01 for target-match objectives) AND you don't see "
    "an obvious topology variation that would do better. "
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
    chromaticity: Chromaticity | None = None,
) -> SparseVerdict:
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
                    requirements, lattice, sparse_result, chromaticity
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
    chromaticity: Chromaticity | None = None,
) -> str:
    loss_trace = [it.loss for it in sparse_result.iterations]
    parts = [
        "Requirements:\n" + requirements.model_dump_json(indent=2),
        "Lattice:\n" + lattice.model_dump_json(indent=2),
        f"Sparse pre-eval pass — {len(loss_trace)} evaluations.\n"
        f"Loss trace (iter 0 = planner's initial): {loss_trace}\n"
        f"Initial loss: {sparse_result.initial_loss}\n"
        f"Best loss so far: {sparse_result.best_loss}\n"
        f"Best params found: {sparse_result.best_params}",
    ]
    if chromaticity is not None:
        if chromaticity.well_defined:
            parts.append(
                f"Chromaticity (ξ = dν/dδ) at the planner's initial lattice: "
                f"ξ_x={chromaticity.xi_x:+.3g}, ξ_y={chromaticity.xi_y:+.3g}. "
                "Natural quad-only chromaticity is typically negative O(1) per "
                "plane; corrected designs land near |ξ|<0.5."
            )
        else:
            parts.append(
                "Chromaticity: undefined — Twiss propagation failed "
                "(lattice is unstable). Treat as infeasible."
            )
    return "\n\n".join(parts)


class LiteLLMReporter:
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
    except ImportError as exc:  # pragma: no cover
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
