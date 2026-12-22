"""LLM-backed Markdown reporting."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from .chromaticity import Chromaticity
from .config import LLMRuntimeConfig
from .models import (
    LatticeDesign,
    MetricValue,
    OptimizationResult,
    ParsedRequirements,
    ReportOutput,
    SimulationResult,
    SparseVerdict,
    StagePlan,
    StageReport,
    StageResult,
    StageSpec,
    StageVerdict,
)
from .objectives_transform import (
    ChromaticityMatch,
    FreeTextObjective,
    MinimizeFinalBeta,
    ObjectiveProgram,
    TwissMatch,
    TypedObjective,
)
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

_REPORT_SYSTEM_PROMPT = (
    "You write concise summary reports for accelerator-lattice design runs. "
    "The request comes in as a loose schema: read 'goal' for the user's "
    "one-sentence framing, 'objectives' for the free-text goals the "
    "optimizer was scored against, 'constraints' for the structural rules "
    "the planner had to satisfy, and 'available_elements' for the kinds of "
    "magnets the planner was allowed to use. Return ONLY a JSON object "
    "with these fields: 'name' — a short label (≤80 chars) for a list of "
    "past runs (e.g. 'FODO match β=3m, 1 GeV e⁻'); 'report' — a short "
    "Markdown body (3-6 paragraphs) summarizing what the user asked for, "
    "the lattice the planner produced, how the optimizer converged, and "
    "what the tuned design achieves. Use ## headings sparingly. "
    "'stage_reports' — a JSON array, one entry per stage described in the "
    "user prompt's 'Stages' block, in the SAME ORDER; each entry has "
    "{'stage_id': str, 'description': str, 'status': 'done'|'skipped'|'error', "
    "'kind': 'optimizer'|'best-solution'|'custom', 'metrics': [], "
    "'notes': str (1-2 sentences summarizing what this stage achieved or "
    "why it didn't), 'initial_loss': float|null, 'best_loss': float|null, "
    "'iterations': int, 'error': str|null (required when status='error')}. "
    "Leave 'metrics': [] — the framework fills numeric metrics from the "
    "stage's simulation result. When the user prompt has no 'Stages' block, "
    "return 'stage_reports': []. "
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
    stage_results: list[StageResult] | None = None,
    stage_plan: StagePlan | None = None,
    typed_objectives: list[TypedObjective] | None = None,
    objective_program: ObjectiveProgram | None = None,
) -> ReportOutput:
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _REPORT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_report_prompt(
                    requirements,
                    lattice,
                    simulation,
                    optimization,
                    tuned_simulation,
                    sparse_verdict,
                    chromaticity,
                    stage_results,
                    stage_plan,
                    typed_objectives,
                    objective_program,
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
    payload = json.loads(text)
    # Pop stage_reports off the LLM payload so ReportOutput.model_validate
    # doesn't reject the whole response when the LLM's per-stage entries
    # fail the StageReport validator (e.g. it used status='ok' instead of
    # 'done', or forgot 'error' on an error stage). We rebuild that field
    # from the deterministic reporter as a fallback whenever the LLM's
    # entries are absent, empty on a multi-stage run, or invalid.
    llm_stage_reports = payload.pop("stage_reports", None)
    output = ReportOutput.model_validate(payload)
    output_stage_reports = _resolve_stage_reports(
        llm_stage_reports,
        stage_results,
        stage_plan,
        typed_objectives,
    )
    return output.model_copy(update={"stage_reports": output_stage_reports})


def _resolve_stage_reports(
    llm_stage_reports: Any,
    stage_results: list[StageResult] | None,
    stage_plan: StagePlan | None,
    typed_objectives: list[TypedObjective] | None,
) -> list[StageReport]:
    """Prefer the LLM's stage_reports when they parse cleanly and cover
    every stage; otherwise fall back to the deterministic per-stage report
    so the frontend always has something to render."""
    from pydantic import TypeAdapter, ValidationError

    deterministic = _build_stage_reports(stage_results, stage_plan, typed_objectives)
    if not stage_results:
        # 0-stage run: LLM's stage_reports should be [] too. Trust it.
        if isinstance(llm_stage_reports, list) and not llm_stage_reports:
            return []
        return deterministic
    if not isinstance(llm_stage_reports, list) or not llm_stage_reports:
        return deterministic
    try:
        parsed = TypeAdapter(list[StageReport]).validate_python(llm_stage_reports)
    except ValidationError:
        return deterministic
    # Cross-check: LLM's entries must cover every stage in the plan. If a
    # stage id is missing, splice the deterministic entry in place so no
    # stage silently disappears from the report.
    llm_by_id = {sr.stage_id: sr for sr in parsed}
    return [
        (
            det.model_copy(update={"notes": llm_by_id[det.stage_id].notes})
            if det.stage_id in llm_by_id
            else det
        )
        for det in deterministic
    ]


def _build_report_prompt(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    optimization: OptimizationResult | None,
    tuned_simulation: SimulationResult | None,
    sparse_verdict: SparseVerdict | None = None,
    chromaticity: Chromaticity | None = None,
    stage_results: list[StageResult] | None = None,
    stage_plan: StagePlan | None = None,
    typed_objectives: list[TypedObjective] | None = None,
    objective_program: ObjectiveProgram | None = None,
) -> str:
    parts = [
        "Requirements:\n" + requirements.model_dump_json(indent=2),
        "Lattice:\n" + lattice.model_dump_json(indent=2),
        f"Initial simulation status: {simulation.status}; "
        f"outgoing β_x={simulation.outgoing.beta_x_m:.3g} m, "
        f"β_y={simulation.outgoing.beta_y_m:.3g} m.",
    ]
    if objective_program is not None:
        parts.append(
            "The optimizer scored evaluations against an LLM-generated Python "
            "objective function.\n"
            f"Program: {objective_program.name}\n"
            f"Rationale: {objective_program.rationale or '(none provided)'}\n"
            f"Source:\n{objective_program.source}\n"
            "Reference the rationale in your summary so the physicist sees how "
            "their free-text objective was translated into executable code."
        )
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
    if stage_results and stage_plan is not None:
        specs_by_id = {s.id: s for s in stage_plan.stages}
        stage_lines = ["Stages (produce one stage_reports entry per stage below):"]
        for sr in stage_results:
            spec = specs_by_id.get(sr.stage_id)
            desc = spec.description if spec is not None else ""
            obj_summary = (
                ", ".join(
                    requirements.objectives[i]
                    for i in spec.objectives
                    if i < len(requirements.objectives)
                )
                if spec
                else ""
            )
            if spec is not None and typed_objectives:
                obj_summary = ", ".join(
                    typed_objectives[i].kind
                    for i in spec.objectives
                    if i < len(typed_objectives)
                )
            stage_lines.append(
                f"  - stage_id={sr.stage_id} ({desc}); "
                f"objectives=[{obj_summary}]; status={sr.status}"
            )
            if sr.optimization_result is not None:
                stage_lines.append(
                    f"      loss {sr.optimization_result.initial_loss} → "
                    f"{sr.optimization_result.best_loss} "
                    f"({sr.optimization_result.total_iterations} iters)"
                )
            if sr.confirmed_residuals is not None:
                stage_lines.append(
                    f"      Confirmed run objectives at stage exit: {sr.confirmed_residuals}"
                )
            if sr.error:
                stage_lines.append(f"      error: {sr.error}")
            # Step-5 verdict: advisory context so the reporter LLM can
            # narrate the stage-level judge's take. Skip zero-confidence
            # placeholders — those carry no signal.
            v = sr.verdict
            if v is not None and v.confidence > 0.0:
                stage_lines.append(
                    f"      judge: feasible={v.feasible} "
                    f"(conf={v.confidence:.2f}, next_action={v.next_action}); "
                    f"{v.reason}"
                )
        parts.append("\n".join(stage_lines))
    return "\n\n".join(parts)


_SPARSE_VERDICT_SYSTEM_PROMPT = (
    "You judge whether a particle accelerator lattice can be optimized to satisfy "
    "the user's goal + objectives (a loose free-text list of measurable targets), "
    "based on a sparse pre-evaluation pass of a few "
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


def build_deterministic_report(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    optimization: OptimizationResult | None,
    tuned_simulation: SimulationResult | None,
    lattice_file_path: str | None,
    beam_file_path: str | None,
    chromaticity: Chromaticity | None = None,
    stage_results: list[StageResult] | None = None,
    stage_plan: StagePlan | None = None,
    typed_objectives: list[TypedObjective] | None = None,
) -> ReportOutput:
    """Assemble a ReportOutput from run state without invoking an LLM.

    Used by the optimization-only fast path (both lattice and beam files
    supplied) and by the LLM path as a fallback when the LLM omits or
    malforms ``stage_reports``. ``stage_results``/``stage_plan``/
    ``typed_objectives`` are optional — when provided the reporter also
    populates ``ReportOutput.stage_reports`` (one entry per stage) and
    appends a per-stage summary block to the markdown body. When absent
    (legacy 0-stage callers), the return matches the pre-step-4 shape
    byte-for-byte except that ``stage_reports`` defaults to ``[]``.
    """
    name = _deterministic_report_name(lattice_file_path, beam_file_path)
    stage_reports = _build_stage_reports(stage_results, stage_plan, typed_objectives)
    body = _deterministic_report_body(
        requirements,
        lattice,
        simulation,
        optimization,
        tuned_simulation,
        lattice_file_path,
        beam_file_path,
        chromaticity,
        stage_results,
    )
    return ReportOutput(name=name, report=body, stage_reports=stage_reports)


def _build_stage_reports(
    stage_results: list[StageResult] | None,
    stage_plan: StagePlan | None,
    typed_objectives: list[TypedObjective] | None,
) -> list[StageReport]:
    """Map each StageResult to a StageReport. Empty list when the
    orchestrator wasn't used (0-stage byte-parity case)."""
    if not stage_results:
        return []
    specs_by_id: dict[str, StageSpec] = {}
    if stage_plan is not None:
        specs_by_id = {s.id: s for s in stage_plan.stages}
    reports: list[StageReport] = []
    for sr in stage_results:
        spec = specs_by_id.get(sr.stage_id)
        reports.append(_build_stage_report(sr, spec, typed_objectives or []))
    return reports


def _build_stage_report(
    sr: StageResult,
    spec: StageSpec | None,
    typed_objectives: list[TypedObjective],
) -> StageReport:
    description = spec.description if spec is not None else ""
    if sr.status == "skipped":
        return StageReport(
            stage_id=sr.stage_id,
            description=description,
            status="skipped",
            notes="stage did not run",
        )
    if sr.status in {"failed", "aborted"}:
        return StageReport(
            stage_id=sr.stage_id,
            description=description,
            status="error",
            error=sr.error or (sr.verdict.reason if sr.verdict else sr.status),
        )
    # status == "ok": pull loss + iterations from the opt result and
    # populate objective-specific metrics from the tuned simulation.
    opt = sr.optimization_result
    if opt is not None and opt.best_losses and not typed_objectives:
        metrics = [
            MetricValue(
                name=key,
                label=key,
                value=value,
                initial=(opt.initial_losses or {}).get(key),
            )
            for key, value in opt.best_losses.items()
        ]
    else:
        metrics = _stage_metrics(sr, spec, typed_objectives)
    return StageReport(
        stage_id=sr.stage_id,
        description=description,
        status="done",
        kind="optimizer",
        metrics=metrics,
        initial_loss=opt.initial_loss if opt is not None else None,
        best_loss=opt.best_loss if opt is not None else None,
        iterations=opt.total_iterations if opt is not None else 0,
    )


def _stage_metrics(
    sr: StageResult,
    spec: StageSpec | None,
    typed_objectives: list[TypedObjective],
) -> list[MetricValue]:
    """Objective-kind-specific per-stage metrics. Uses the tuned
    SimulationResult's outgoing Twiss for beta/alpha objectives. Returns
    an empty list when the stage spec, typed objectives, or tuned
    simulation aren't available — the reporter degrades to loss-only."""
    if spec is None or not typed_objectives or sr.simulation_result is None:
        return []
    metrics: list[MetricValue] = []
    tuned_out = sr.simulation_result.outgoing
    for idx in spec.objectives:
        if idx >= len(typed_objectives):
            continue
        obj = typed_objectives[idx]
        if isinstance(obj, TwissMatch):
            if obj.beta_x_m is not None:
                metrics.append(
                    MetricValue(
                        name="beta_x_out",
                        label="β_x at exit",
                        value=float(tuned_out.beta_x_m),
                        unit="m",
                        initial=float(obj.beta_x_m),
                    )
                )
            if obj.beta_y_m is not None:
                metrics.append(
                    MetricValue(
                        name="beta_y_out",
                        label="β_y at exit",
                        value=float(tuned_out.beta_y_m),
                        unit="m",
                        initial=float(obj.beta_y_m),
                    )
                )
            if obj.alpha_x is not None:
                metrics.append(
                    MetricValue(
                        name="alpha_x_out",
                        label="α_x at exit",
                        value=float(tuned_out.alpha_x),
                        initial=float(obj.alpha_x),
                    )
                )
            if obj.alpha_y is not None:
                metrics.append(
                    MetricValue(
                        name="alpha_y_out",
                        label="α_y at exit",
                        value=float(tuned_out.alpha_y),
                        initial=float(obj.alpha_y),
                    )
                )
        elif isinstance(obj, ChromaticityMatch):
            # ξ values live on the tuned_chromaticity — not on the stage
            # result today. Reporter surfaces the target only so the
            # frontend has SOMETHING to render; a follow-up commit that
            # threads Chromaticity per stage will populate `value`.
            if obj.chromaticity_x is not None:
                metrics.append(
                    MetricValue(
                        name="chrom_x_target",
                        label="ξ_x target",
                        value=float(obj.chromaticity_x),
                    )
                )
            if obj.chromaticity_y is not None:
                metrics.append(
                    MetricValue(
                        name="chrom_y_target",
                        label="ξ_y target",
                        value=float(obj.chromaticity_y),
                    )
                )
        elif isinstance(obj, MinimizeFinalBeta):
            metrics.append(
                MetricValue(
                    name="beta_x_out",
                    label="β_x at exit",
                    value=float(tuned_out.beta_x_m),
                    unit="m",
                )
            )
            metrics.append(
                MetricValue(
                    name="beta_y_out",
                    label="β_y at exit",
                    value=float(tuned_out.beta_y_m),
                    unit="m",
                )
            )
        elif isinstance(obj, FreeTextObjective):
            # No numeric metric — the free-text objective's intent lives in
            # the report body, not in a MetricValue.
            pass
    return metrics


def _deterministic_report_name(
    lattice_file_path: str | None, beam_file_path: str | None
) -> str:
    if lattice_file_path and beam_file_path:
        # Budget: 80 char cap on ReportOutput.name — keep the two basenames
        # legible even when the caller passed absolute HPC paths.
        lat = os.path.basename(lattice_file_path)
        beam = os.path.basename(beam_file_path)
        candidate = f"Optimized {lat} vs {beam}"
        if len(candidate) <= 80:
            return candidate
        # Split the budget between the two names; leave room for "Optimized … vs …".
        room = 80 - len("Optimized  vs ")
        each = max(6, room // 2)
        return f"Optimized {_truncate(lat, each)} vs {_truncate(beam, each)}"
    if lattice_file_path:
        return _truncate(f"Optimized {os.path.basename(lattice_file_path)}", 80)
    if beam_file_path:
        return _truncate(
            f"Optimized user lattice vs {os.path.basename(beam_file_path)}", 80
        )
    return "Optimized user-supplied lattice"


def _truncate(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    if limit <= 1:
        return s[:limit]
    return s[: limit - 1] + "…"


def _deterministic_report_body(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    simulation: SimulationResult,
    optimization: OptimizationResult | None,
    tuned_simulation: SimulationResult | None,
    lattice_file_path: str | None,
    beam_file_path: str | None,
    chromaticity: Chromaticity | None,
    stage_results: list[StageResult] | None = None,
) -> str:
    lines: list[str] = []
    lat = os.path.basename(lattice_file_path) if lattice_file_path else "user lattice"
    beam = os.path.basename(beam_file_path) if beam_file_path else "user beam"
    lines.append(
        f"The starting lattice was `{lat}`. The evaluated line is `{lattice.name}`. "
        + (f"The uploaded beam was `{beam}`. " if beam_file_path else "")
        + "This report uses recorded results. No LLM was invoked to write it."
    )
    lines.append("")
    lines.append(f"**Goal.** {requirements.goal}")

    if requirements.objectives:
        lines.append("")
        lines.append("## Objectives")
        for obj in requirements.objectives:
            lines.append(f"- {obj}")

    kinds = _lattice_summary(lattice)
    if kinds:
        lines.append("")
        lines.append("## Lattice")
        lines.append(f"{len(lattice.elements)} elements: {kinds}.")

    if optimization is not None:
        lines.append("")
        lines.append("## Optimization")
        lines.append(
            f"{optimization.total_iterations} evaluations. "
            f"{_describe_loss_change(optimization.initial_loss, optimization.best_loss)}"
        )
        residuals = _per_objective_residuals(optimization)
        if residuals:
            lines.append("")
            lines.append("| objective | initial | tuned | change |")
            lines.append("| --- | ---: | ---: | ---: |")
            lines.extend(residuals)

    twiss_rows = _twiss_rows(simulation, tuned_simulation)
    if twiss_rows:
        lines.append("")
        lines.append("## Twiss at exit")
        lines.append("| parameter | initial | tuned | change |")
        lines.append("| --- | ---: | ---: | ---: |")
        lines.extend(twiss_rows)

    if chromaticity is not None:
        lines.append("")
        lines.append("## Chromaticity")
        if chromaticity.well_defined:
            lines.append(
                f"ξ_x = {chromaticity.xi_x:+.3g}, ξ_y = {chromaticity.xi_y:+.3g}."
            )
        else:
            lines.append("Undefined — Twiss propagation failed (lattice unstable).")

    if stage_results:
        lines.append("")
        lines.append("## Stages")
        lines.append(
            "| stage | status | iterations | initial loss | tuned loss | change |"
        )
        lines.append("| --- | :---: | ---: | ---: | ---: | ---: |")
        for sr in stage_results:
            if sr.status == "ok" and sr.optimization_result is not None:
                init_v = sr.optimization_result.initial_loss
                best_v = sr.optimization_result.best_loss
                iters = sr.optimization_result.total_iterations
                lines.append(
                    f"| **{sr.stage_id}** | done | {iters} | "
                    f"{_fmt_precise(init_v)} | {_fmt_precise(best_v)} | "
                    f"{_fmt_change(init_v, best_v)} |"
                )
            elif sr.status == "skipped":
                lines.append(f"| **{sr.stage_id}** | skipped | — | — | — | — |")
            else:
                err = (sr.error or "unknown error").replace("|", r"\|")[:80]
                lines.append(f"| **{sr.stage_id}** | error | — | — | — | {err} |")

    if stage_results and stage_results[-1].confirmed_residuals is not None:
        lines.extend(["", "## Confirmed objectives on the final lattice", ""])
        for key, value in stage_results[-1].confirmed_residuals.items():
            lines.append(f"- `{key}` = {_fmt_precise(value)}")

    return "\n".join(lines).strip() + "\n"


def _lattice_summary(lattice: LatticeDesign) -> str:
    counts: dict[str, int] = {}
    for el in lattice.elements:
        counts[el.kind] = counts.get(el.kind, 0) + 1
    return ", ".join(f"{n}× {k}" for k, n in counts.items())


def _fmt_float(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3g}"


def _fmt_precise(x: float | None) -> str:
    """Same shape as ``_fmt_float`` but with one more significant digit so
    a small tuned-vs-initial delta doesn't collapse to a same-looking pair
    (e.g. 2.5723 → 2.5698 would both print as "2.57" under .3g and read
    as "nothing happened")."""
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1000 or ax < 0.001:
        return f"{x:.4g}"
    return f"{x:.4g}"


def _fmt_change(init_v: float | None, tuned_v: float | None) -> str:
    """Human description of the initial→tuned move for a table cell.

    - Both None → em-dash.
    - Exactly equal → "unchanged".
    - Otherwise → signed absolute delta plus percent when initial is nonzero
      (e.g. "−0.42 (−16%)"), signed absolute delta only when initial is 0."""
    if init_v is None or tuned_v is None:
        return "—"
    if init_v == tuned_v:
        return "unchanged"
    delta = tuned_v - init_v
    sign = "−" if delta < 0 else "+"
    magnitude = _fmt_precise(abs(delta))
    if abs(init_v) > 1e-12:
        pct = abs(delta / init_v) * 100
        return f"{sign}{magnitude} ({sign}{pct:.1f}%)"
    return f"{sign}{magnitude}"


def _describe_loss_change(init_v: float | None, tuned_v: float | None) -> str:
    """One-sentence prose describing the top-line loss trajectory. Used
    in place of the older cryptic "loss X → Y (L∞ to ideal-zero)" line so
    an operator can read the outcome without knowing the scoring metric."""
    if init_v is None or tuned_v is None:
        return "Optimization did not report a loss trajectory."
    if init_v == tuned_v:
        return (
            f"Loss began and finished at {_fmt_precise(init_v)} — "
            "the optimizer did not improve on the initial point."
        )
    delta = tuned_v - init_v
    if abs(init_v) > 1e-12:
        pct = abs(delta / init_v) * 100
        pct_txt = f" ({pct:.1f}%)"
    else:
        pct_txt = ""
    if delta < 0:
        return (
            f"Loss reduced from {_fmt_precise(init_v)} to "
            f"{_fmt_precise(tuned_v)}{pct_txt} improvement."
        )
    return (
        f"Loss rose from {_fmt_precise(init_v)} to "
        f"{_fmt_precise(tuned_v)}{pct_txt} — the initial point was the best."
    )


def _per_objective_residuals(optimization: OptimizationResult) -> list[str]:
    if not (optimization.initial_losses and optimization.best_losses):
        return []
    rows: list[str] = []
    for name in optimization.objective_names:
        init_v = optimization.initial_losses.get(name)
        best_v = optimization.best_losses.get(name)
        if init_v is None or best_v is None:
            continue
        rows.append(
            f"| {name} | {_fmt_precise(init_v)} | {_fmt_precise(best_v)} | "
            f"{_fmt_change(init_v, best_v)} |"
        )
    return rows


def _twiss_rows(
    simulation: SimulationResult, tuned_simulation: SimulationResult | None
) -> list[str]:
    if tuned_simulation is None:
        return []
    initial = simulation.outgoing
    tuned = tuned_simulation.outgoing
    metrics = [
        ("β_x [m]", initial.beta_x_m, tuned.beta_x_m),
        ("β_y [m]", initial.beta_y_m, tuned.beta_y_m),
        ("α_x", initial.alpha_x, tuned.alpha_x),
        ("α_y", initial.alpha_y, tuned.alpha_y),
        ("η_x [m]", initial.dispersion_x_m, tuned.dispersion_x_m),
        ("η_y [m]", initial.dispersion_y_m, tuned.dispersion_y_m),
    ]
    rows: list[str] = []
    for label, init_v, tuned_v in metrics:
        # Suppress rows that didn't move — a dispersion row of 0 → 0 is noise
        # in a report about what the optimizer actually did.
        if abs(init_v) < 1e-9 and abs(tuned_v) < 1e-9:
            continue
        rows.append(
            f"| {label} | {_fmt_precise(init_v)} | {_fmt_precise(tuned_v)} | "
            f"{_fmt_change(init_v, tuned_v)} |"
        )
    return rows


_STAGE_JUDGE_SYSTEM_PROMPT = (
    "You judge a single stage of a multi-stage particle-accelerator "
    "optimization run. You see the stage's typed objectives, the frozen "
    "variables carried over from prior stages, the loss trajectory the "
    "optimizer produced, the tuned Twiss/beam parameters at the exit of "
    "the tuned lattice, and — when this is a retry — a compact summary of "
    "prior attempts of THIS stage (attempt index, best_loss, verdict). "
    "Return ONLY a JSON object with: "
    "'feasible' (bool: did this stage's optimizer meaningfully hit its "
    "own objectives — NOT the whole run's, just this stage's), "
    "'confidence' (float in [0.0, 1.0] — 0.9+ for clear success or clear "
    "failure, 0.3-0.7 for ambiguous outcomes, ≤0.2 when signals conflict), "
    "'reason' (≤600 chars, 1-3 short sentences, physics-informed — cite "
    "the concrete numbers you saw), 'should_reoptimize' (bool: would a "
    "rerun of THIS stage with the same objectives realistically do better), "
    "and 'next_action' ('accept' | 'retry_same_stage' | 'redesign_topology' "
    "| 'abort_plan'). "
    "'accept' is the default — the stage's outcome is good enough to freeze "
    "and move on. 'retry_same_stage' means the stage's objectives are "
    "reachable but the optimizer under-converged (e.g. loss trace hadn't "
    "plateaued, or a re-seed would likely help) — the orchestrator will "
    "re-run this stage with a different seed, up to a run-mode-dependent "
    "cap. If prior_attempts shows the same stage already tried and best_loss "
    "did NOT meaningfully improve, prefer 'accept' over another 'retry' — "
    "further retries at the same problem/lattice are unlikely to help. "
    "'redesign_topology' is the outer-loop escalation for cases where the "
    "stage's LATTICE is fundamentally wrong for the goal — not just under-"
    "converged. Vote it when: the loss floor is high AND the physics of "
    "the tuned lattice shows a topology gap (e.g. β_x diverged and the "
    "lattice has no focusing quadrupole where one is needed; a "
    "chromaticity target missed and the tuned β_x profile shows dispersion "
    "is zero everywhere — the lattice has no dipole; an R_16 target missed "
    "and no bend upstream of the screen). The orchestrator will hand the "
    "failed lattice + your reason to the planner LLM, which will emit a "
    "new topology, and re-run BO on it — bounded by max_plan_redesigns per "
    "run so an over-eager verdict can't loop forever. If prior_attempts "
    "shows an EARLIER redesign of this stage already tried and best_loss "
    "still didn't converge, prefer 'accept' or 'abort_plan' over another "
    "'redesign_topology' — the planner is unlikely to invent a new "
    "topology that reaches the goal on this retry budget. "
    "'abort_plan' means this stage's failure invalidates downstream stages "
    "(e.g. β_x diverged so the frozen quadrupole values will corrupt every "
    "later stage's starting lattice) AND redesigning the topology is "
    "unlikely to help either — the goal itself may be infeasible with the "
    "available_elements set. "
    "Do not include markdown fences around the JSON."
)


def judge_stage_result(
    *,
    requirements: ParsedRequirements,
    stage: StageSpec,
    stage_objectives: list[str | TypedObjective],
    frozen_snapshot: dict[str, float],
    result: StageResult,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    prior_attempts: list[StageResult] | None = None,
) -> StageVerdict:
    """LLM judgment of one stage's outcome.

    Mirrors :func:`judge_sparse_eval`'s propagate-on-exception contract —
    the orchestrator catches, synthesizes a fail-open StageVerdict, and
    keeps running. Never called on the fast path: the caller must gate on
    ``runtime is None`` upstream.

    ``prior_attempts`` is the chronological list of earlier same-stage
    attempts (empty on attempt 0). Passed into the prompt as a compact
    summary — the judge uses it to avoid voting ``retry_same_stage`` when
    prior retries already showed no meaningful improvement in ``best_loss``,
    which would otherwise burn the whole retry budget without progress.
    """
    client = completion_client or _load_litellm_completion()
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _STAGE_JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_stage_judge_prompt(
                    requirements,
                    stage,
                    stage_objectives,
                    frozen_snapshot,
                    result,
                    prior_attempts or [],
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
    return StageVerdict.model_validate(json.loads(text))


def _build_stage_judge_prompt(
    requirements: ParsedRequirements,
    stage: StageSpec,
    stage_objectives: list[str | TypedObjective],
    frozen_snapshot: dict[str, float],
    result: StageResult,
    prior_attempts: list[StageResult],
) -> str:
    parts = [
        "Requirements:\n" + requirements.model_dump_json(indent=2),
        "Stage under judgment:\n" + stage.model_dump_json(indent=2),
        "Stage objectives:\n"
        + json.dumps(
            [
                o if isinstance(o, str) else o.model_dump(mode="json")
                for o in stage_objectives
            ],
            indent=2,
        ),
        "Frozen variables carried in from prior stages (name → value):\n"
        + json.dumps(frozen_snapshot, indent=2, sort_keys=True),
    ]
    if result.confirmed_residuals is not None:
        parts.append(
            "Confirmed run objectives at stage exit:\n"
            + json.dumps(result.confirmed_residuals)
        )
    if result.exit_observables:
        parts.append(
            "Measured exit observables:\n" + json.dumps(result.exit_observables)
        )
    if prior_attempts:
        parts.append(
            "Prior attempts of THIS stage (chronological — the current attempt is "
            f"#{len(prior_attempts) + 1}):\n"
            + json.dumps(_summarize_prior_attempts(prior_attempts), indent=2)
        )
    # Post-0.5 (M2 consumer swap): the LLM's ObjectiveProgram may have
    # emitted residual keys that aren't in the typed-class vocabulary
    # (e.g. `momentum_resolution`, `survival_penalty`) — surface the
    # actual BO objective keys that ran so the judge grades against
    # what the user asked for, not the typed-derived proxy. When
    # result.problem is None (fast-path or pre-M2-consumer-swap fixture)
    # this block is silently skipped.
    if result.problem is not None:
        actual_keys = sorted(result.problem.objectives.keys())
        parts.append(
            "BO objective keys actually optimized:\n" + json.dumps(actual_keys) + "\n"
            "Objective description (from the LLM-authored program's rationale):\n"
            + result.problem.objective_description
        )
    opt = result.optimization_result
    if opt is not None:
        loss_trace = [it.loss for it in opt.iterations]
        parts.append(
            f"Optimizer trace — {len(loss_trace)} evaluations.\n"
            f"Loss trace: {loss_trace}\n"
            f"Initial loss: {opt.initial_loss}\n"
            f"Best loss: {opt.best_loss}\n"
            f"Best params: {opt.best_params}\n"
            f"Initial residuals: {opt.initial_losses}\nBest residuals: {opt.best_losses}"
        )
    else:
        parts.append("Optimizer produced no result (stage failed before running).")
    sim = result.simulation_result
    if sim is not None and sim.status == "ok":
        out = sim.outgoing
        parts.append(
            "Tuned lattice exit Twiss/beam:\n"
            f"β_x={out.beta_x_m:.4g} m, α_x={out.alpha_x:.4g}, "
            f"β_y={out.beta_y_m:.4g} m, α_y={out.alpha_y:.4g}, "
            f"σ_x={out.sigma_x_m:.4g} m, σ_y={out.sigma_y_m:.4g} m."
        )
    elif sim is not None:
        parts.append(
            f"Tuned simulation status={sim.status} — {sim.error or 'no detail'}."
        )
    if result.status == "failed" and result.error:
        parts.append(f"Stage terminated with error: {result.error}")
    return "\n\n".join(parts)


def _summarize_prior_attempts(
    prior_attempts: list[StageResult],
) -> list[dict[str, object]]:
    """Compact per-attempt summary: what the LLM needs to decide whether
    another retry is worthwhile, without pasting the whole optimizer trace
    (which would blow the prompt budget on multi-attempt runs)."""
    summary: list[dict[str, object]] = []
    for i, pa in enumerate(prior_attempts):
        opt = pa.optimization_result
        verdict = pa.verdict
        summary.append(
            {
                "attempt_index": i,
                "status": pa.status,
                "best_loss": None if opt is None else opt.best_loss,
                "initial_loss": None if opt is None else opt.initial_loss,
                "verdict_next_action": None if verdict is None else verdict.next_action,
                "verdict_reason": None if verdict is None else verdict.reason,
            }
        )
    return summary


def _load_litellm_completion() -> CompletionClient:
    try:
        from litellm import completion
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError(
            "LLM reporting requires `litellm`; run `uv sync`."
        ) from exc
    return completion


def _response_text(response: Any) -> str:
    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return message["content"]
    return message.content
