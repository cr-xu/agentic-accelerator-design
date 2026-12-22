"""Multi-stage optimization orchestrator.

Consumes a :class:`StagePlan` (see ``models.py``) and drives one Xopt
optimization per :class:`StageSpec` in order, feeding stage N's tuned
lattice into stage N+1 via :func:`apply_parameters`. Emits StageEvent-shaped
dicts to an optional ``on_event`` callback so the server layer (commit 3)
can fan them out over SSE.

Deliberately pure: no ``Run`` object, no filesystem, no LiteLLM. All I/O
happens in the caller via ``on_event``.

Event schema — pinned here so the server (commit 3) and frontend (commit 5)
have one contract::

    {
        "stage_id": str,        # StageSpec.id
        "stage_index": int,     # 0-based
        "total_stages": int,
        "event": Literal[
            "stage_started", "stage_program", "stage_iter",
            "stage_verdict", "stage_done", "stage_failed",
            "stage_aborted", "stage_skipped", "stage_redesign_requested",
        ],
        "payload": dict,        # per-event fields, see below
    }

Per-event ``payload``:

    stage_started: {"spec": StageSpec.model_dump(mode="json")}
    stage_program: {"program_name": str | None,
                    "program_rationale": str | None,
                    "program_source":    str | None}
    stage_iter:    <the iter dict run_optimization's on_iteration passes>
    stage_verdict: {"stage_id": str,
                    "verdict": StageVerdict.model_dump(mode="json")}
    stage_redesign_requested:
                   {"stage_id": str,
                    "attempt_index": int,
                    "reason": str,
                    "failing_lattice": dict | None,
                    "best_loss": float | None}
    stage_done:    {"result": StageResult.model_dump(mode="json")}
    stage_failed:  {"result": StageResult.model_dump(mode="json"),
                    "error":  str}
    stage_aborted: {"result": StageResult.model_dump(mode="json"),
                    "reason": str}
    stage_skipped: {"reason": str}
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Literal

from .config import LLMRuntimeConfig
from .models import (
    LatticeDesign,
    ParsedRequirements,
    StageMemory,
    StagePlan,
    StageResult,
    StageSpec,
    StageVerdict,
    VocsVariable,
    beam_for_pipeline,
)
from .objectives_transform import (
    ObjectiveProgram,
    render_objective_program,
)
from .optimization import (
    apply_parameters,
    build_optimization_problem,
    resolve_objective_keys,
    run_optimization,
    score_confirmed_program,
    validate_objective_sample,
)
from .simulation import DEFAULT_NUM_PARTICLES, simulate_design_full
from .simulation_backends.output import SimulationOutput

logger = logging.getLogger(__name__)

StageEvent = Literal[
    "stage_started",
    "stage_program",
    "stage_iter",
    "stage_verdict",
    "stage_done",
    "stage_failed",
    "stage_aborted",
    "stage_skipped",
    "stage_redesign_requested",
]
OnStageEvent = Callable[[dict[str, Any]], None]


def derive_stage_plan(
    requirements: ParsedRequirements,
    objectives: list[str],
    lattice: LatticeDesign | None = None,
) -> StagePlan | None:
    """Build one stage per nonempty objective. Stage indices refer to confirmed text."""
    stages: list[StageSpec] = []
    for i, obj in enumerate(objectives):
        if not obj.strip():
            continue
        stage_number = len(stages) + 1
        stages.append(
            StageSpec(
                id=f"stage-{stage_number}",
                description=obj[:80],
                objectives=[i],
                starting_lattice_from=(
                    f"stage-{stage_number - 1}" if stage_number > 1 else None
                ),
            )
        )
    if not stages:
        return None
    return StagePlan(derivation="one_per_objective", stages=stages)


def _select_objectives_for_stage(
    objectives: list[str], indices: list[int]
) -> list[str]:
    """Return the objective strings at the given indices, in order."""
    return [objectives[i] for i in indices]


# Fail-open placeholder verdict emitted when no LLM is configured (fast path)
# or the judge raises. Kept as a factory so callers get a fresh instance —
# StageVerdict is a Pydantic model and shared instances would be surprising.
def _placeholder_verdict(reason: str) -> StageVerdict:
    return StageVerdict(
        feasible=True,
        confidence=0.0,
        reason=reason,
        should_reoptimize=False,
        next_action="accept",
    )


JudgeCallable = Callable[..., StageVerdict]


def run_stage_plan(
    plan: StagePlan,
    lattice: LatticeDesign,
    requirements: ParsedRequirements,
    objectives: list[str],
    on_event: OnStageEvent | None = None,
    stop_event: threading.Event | None = None,
    random_evaluations: int = 5,
    bayes_evaluations: int = 20,
    seed: int = 42,
    num_particles: int = DEFAULT_NUM_PARTICLES,
    user_variables: dict[str, VocsVariable] | None = None,
    runtime: LLMRuntimeConfig | None = None,
    completion_client: Any | None = None,
    judge: JudgeCallable | None = None,
    max_stage_retries: int = 0,
    objective_program: ObjectiveProgram | None = None,
    backend: str = "cheetah",
    matched: bool = False,
    coverage_sample: SimulationOutput | None = None,
    executor: object = None,
) -> list[StageResult]:
    """Sequentially drive each ``StageSpec``, feeding tuned lattices forward.

    Failure short-circuits: if any stage returns ``status='failed'`` (either
    from an exception raised by :func:`build_optimization_problem` or from
    :func:`run_optimization` reporting ``status='failed'``), the remaining
    stages are recorded as ``'skipped'`` and returned.

    ``stop_event`` is checked between stages AND passed into
    :func:`run_optimization` so a mid-stage stop halts the current Xopt
    loop immediately (not just at the stage boundary).

    :func:`beam_for_pipeline` is called once at the top — periodic runs
    get a synthetic beam whose particle + energy come from the
    ``PeriodicSolution`` request; transport runs get the resolved beam.
    A raise here (e.g. unresolved BeamFileReference — a pipeline bug)
    marks stage 1 as failed and skips the rest.
    """
    total = len(plan.stages)

    def _emit(event: StageEvent, stage: StageSpec, index: int, payload: dict) -> None:
        if on_event is None:
            return
        on_event(
            {
                "stage_id": stage.id,
                "stage_index": index,
                "total_stages": total,
                "event": event,
                "payload": payload,
            }
        )

    try:
        beam = beam_for_pipeline(requirements)
    except Exception as exc:
        return _fail_stage_1_and_skip_rest(plan, exc, _emit)

    memory = StageMemory()
    results: list[StageResult] = []

    for index, stage in enumerate(plan.stages):
        if stop_event is not None and stop_event.is_set():
            skipped = StageResult(stage_id=stage.id, status="skipped")
            results.append(skipped)
            memory.completed_stages.append(skipped)
            _emit("stage_skipped", stage, index, {"reason": "stopped by user"})
            continue

        starting_lattice = _resolve_starting_lattice(stage, lattice, memory)
        # Seed the starting lattice with frozen values from prior stages so
        # the current stage's variables optimize against a lattice that
        # already reflects earlier stages' locked-in tuning, even when
        # starting_lattice_from resets to base.
        if memory.frozen:
            starting_lattice = apply_parameters(starting_lattice, memory.frozen)
        stage_objectives = _select_objectives_for_stage(objectives, stage.objectives)

        # Exclude frozen variables from this stage's search space so the
        # optimizer doesn't re-tune them. Frozen values are already baked
        # into starting_lattice above; the optimizer sees them as fixed.
        combined_exclude = list(stage.variables_exclude)
        for name in memory.frozen:
            if name not in combined_exclude:
                combined_exclude.append(name)

        _emit("stage_started", stage, index, {"spec": stage.model_dump(mode="json")})

        # Build the per-stage ObjectiveProgram from the stage's slice of the
        # free-text objectives. render_objective_program handles routing:
        # template composition when the stage's strings all match, LLM when
        # any string needs it, ObjectivesUnprocessable when it needs the LLM
        # but there is no runtime — the outer try/except turns that into a
        # stage_failed event with the untemplated strings surfaced.
        try:
            all_objectives = [obj for obj in objectives if obj.strip()]
            if objective_program is not None and stage_objectives == all_objectives:
                stage_program = objective_program
            else:
                stage_program = render_objective_program(
                    stage_objectives,
                    goal=requirements.goal,
                    config=runtime,
                    completion_client=completion_client,
                )
            stage_variables = user_variables
            if user_variables and stage.starting_lattice_from is not None:
                # Carry tuned values forward inside the same declared limits.
                stage_variables = {
                    name: decl.model_copy(update={"initial": None})
                    for name, decl in user_variables.items()
                }
            sample = coverage_sample if index == 0 else None
            seed_lattice = starting_lattice
            initials = {
                k: v.initial
                for k, v in (stage_variables or {}).items()
                if v.initial is not None
                and k not in combined_exclude
                and (not stage.variables_include or k in stage.variables_include)
            }
            if initials:
                seed_lattice = apply_parameters(starting_lattice, initials)
                sample = None
            if sample is None:
                sample = simulate_design_full(
                    beam,
                    seed_lattice,
                    seed=seed,
                    num_particles=num_particles,
                    backend=backend,
                    matched=matched,
                    executor=executor,
                )
            resolve_objective_keys(
                stage_program, sample, requirements, seed_lattice, seed
            )
            problem = build_optimization_problem(
                starting_lattice,
                requirements,
                user_variables=stage_variables,
                include_variables=stage.variables_include or None,
                exclude_variables=combined_exclude or None,
                objective_program=stage_program,
            )
            _emit(
                "stage_program",
                stage,
                index,
                {
                    "program_name": stage_program.name,
                    "program_rationale": stage_program.rationale,
                    "program_source": stage_program.source,
                    "expected_keys": stage_program.expected_keys,
                    "expected_targets": stage_program.expected_targets,
                },
            )
            validate_objective_sample(
                stage_program, sample, problem, requirements, seed_lattice, seed
            )
        except Exception as exc:
            result = StageResult(stage_id=stage.id, status="failed", error=repr(exc))
            results.append(result)
            memory.completed_stages.append(result)
            _emit(
                "stage_failed",
                stage,
                index,
                {
                    "result": result.model_dump(mode="json"),
                    "error": repr(exc),
                },
            )
            _skip_remaining(plan.stages, index + 1, stage.id, results, memory, _emit)
            return results

        def _on_iter(iter_event: dict, *, sid=stage.id, sidx=index) -> None:
            _emit_iter = on_event
            if _emit_iter is None:
                return
            _emit_iter(
                {
                    "stage_id": sid,
                    "stage_index": sidx,
                    "total_stages": total,
                    "event": "stage_iter",
                    "payload": iter_event,
                }
            )

        # Step-6 same-stage retry loop. Attempts 0..max_stage_retries are
        # possible (total = 1 + max_stage_retries). Each attempt reuses
        # the SAME problem and starting_lattice — only the seed changes —
        # so memory.frozen and plan_hash stay immutable. Prior attempts
        # accumulate in a local list; the winning attempt (accept or
        # abort) is what gets appended to results/memory.completed_stages
        # and what freezes into memory.frozen. Retry history is one level
        # deep — enforced by StageResult._validate_prior_attempts_not_nested.
        prior_attempts: list[StageResult] = []
        for attempt_index in range(max_stage_retries + 1):
            attempt_seed = seed + 1000 * attempt_index
            opt_result = run_optimization(
                problem=problem,
                beam=beam,
                lattice=starting_lattice,
                requirements=requirements,
                objective_program=stage_program,
                on_iteration=_on_iter,
                random_evaluations=random_evaluations,
                bayes_evaluations=bayes_evaluations,
                seed=attempt_seed,
                stop_event=stop_event,
                num_particles=num_particles,
                backend=backend,
                matched=matched,
                executor=executor,
            )

            if opt_result.status == "failed":
                # Hard optimizer crash: don't retry — this is not what the
                # judge is for. Preserve pre-step-6 fail-fast behavior;
                # retry only applies to ok-path stages the judge can
                # reason about.
                result = StageResult(
                    stage_id=stage.id,
                    status="failed",
                    problem=problem,
                    optimization_result=opt_result,
                    error=opt_result.error or "optimization returned status='failed'",
                    prior_attempts=prior_attempts,
                )
                results.append(result)
                memory.completed_stages.append(result)
                _emit(
                    "stage_failed",
                    stage,
                    index,
                    {
                        "result": _dump_stage_result(result),
                        "error": result.error,
                    },
                )
                _skip_remaining(
                    plan.stages, index + 1, stage.id, results, memory, _emit
                )
                return results

            tuned_lattice = apply_parameters(starting_lattice, opt_result.best_params)
            tuned_output = simulate_design_full(
                beam,
                tuned_lattice,
                seed=attempt_seed,
                num_particles=num_particles,
                backend=backend,
                matched=matched,
                executor=executor,
            )
            candidate = StageResult(
                stage_id=stage.id,
                status="ok",
                problem=problem,
                optimization_result=opt_result,
                tuned_lattice=tuned_lattice,
                simulation_result=tuned_output.result,
                exit_observables=tuned_output.exit_observables(),
            )
            if index == total - 1 and objective_program is not None:
                candidate.confirmed_residuals = score_confirmed_program(
                    objective_program,
                    tuned_output,
                    requirements,
                    tuned_lattice,
                    attempt_seed,
                )
            invalid_final = (
                index == total - 1
                and objective_program is not None
                and candidate.confirmed_residuals is None
            )
            if tuned_output.result.status != "ok" or invalid_final:
                candidate.status = "failed"
                candidate.error = (
                    tuned_output.result.error
                    or "Confirmed objectives cannot be evaluated on the final lattice"
                )
                results.append(candidate)
                _emit(
                    "stage_failed",
                    stage,
                    index,
                    {"result": _dump_stage_result(candidate), "error": candidate.error},
                )
                _skip_remaining(
                    plan.stages, index + 1, stage.id, results, memory, _emit
                )
                return results
            # Step-5 judge annotates BEFORE the freeze/retry decision so
            # abort_plan can veto and retry_same_stage can loop without
            # moving the hook. Runtime=None (fast path) synthesizes a
            # placeholder verdict (next_action="accept"); a judge
            # exception fails open the same way.
            candidate.verdict = _judge_stage_or_fail_open(
                requirements,
                stage,
                stage_objectives,
                memory.frozen,
                candidate,
                runtime,
                completion_client,
                judge,
                prior_attempts,
            )
            _emit(
                "stage_verdict",
                stage,
                index,
                {
                    "stage_id": stage.id,
                    "attempt_index": attempt_index,
                    "verdict": candidate.verdict.model_dump(mode="json"),
                },
            )

            # abort_plan: mark aborted (with prior attempts attached),
            # skip remaining stages, do NOT freeze this stage's params.
            if (
                candidate.verdict is not None
                and candidate.verdict.next_action == "abort_plan"
            ):
                aborted = candidate.model_copy(
                    update={"status": "aborted", "prior_attempts": prior_attempts}
                )
                results.append(aborted)
                memory.completed_stages.append(aborted)
                _emit(
                    "stage_aborted",
                    stage,
                    index,
                    {
                        "result": _dump_stage_result(aborted),
                        "reason": candidate.verdict.reason,
                    },
                )
                _skip_remaining(
                    plan.stages,
                    index + 1,
                    stage.id,
                    results,
                    memory,
                    _emit,
                    reason=f"aborted by judge (stage {stage.id})",
                )
                return results

            # retry_same_stage: loop again if we have budget, otherwise
            # fall through to accept-this-attempt. Logging the cap-hit at
            # INFO makes it visible without failing the run.
            if (
                candidate.verdict is not None
                and candidate.verdict.next_action == "retry_same_stage"
                and attempt_index < max_stage_retries
            ):
                prior_attempts.append(candidate)
                _emit(
                    "stage_retry_attempting",
                    stage,
                    index,
                    {
                        "stage_id": stage.id,
                        "attempt": attempt_index + 2,  # 1-based next attempt
                        "max_attempts": max_stage_retries + 1,
                        "prior_loss": opt_result.best_loss,
                    },
                )
                continue
            if (
                candidate.verdict is not None
                and candidate.verdict.next_action == "retry_same_stage"
                and attempt_index >= max_stage_retries
            ):
                logger.info(
                    "stage %s hit retry cap (%d attempts); accepting last attempt",
                    stage.id,
                    max_stage_retries + 1,
                )

            # A2 redesign_topology: the judge decided this stage's LATTICE
            # is wrong for the goal (not just under-converged) and asks the
            # planner to emit a new topology. Orchestrator-level: accept
            # THIS attempt (freeze it, emit stage_done) AND emit
            # stage_redesign_requested with the judge's reason so the
            # outer loop (server _run_pipeline, A2b) can re-invoke the
            # planner. The stage still freezes because if the outer loop
            # runs out of redesign budget or the planner fails, the
            # current attempt's tuned lattice is the best we've got and
            # downstream stages should have SOMETHING to work with.
            if (
                candidate.verdict is not None
                and candidate.verdict.next_action == "redesign_topology"
            ):
                _emit(
                    "stage_redesign_requested",
                    stage,
                    index,
                    {
                        "stage_id": stage.id,
                        "attempt_index": attempt_index,
                        "reason": candidate.verdict.reason,
                        "failing_lattice": (
                            candidate.tuned_lattice.model_dump(mode="json")
                            if candidate.tuned_lattice is not None
                            else None
                        ),
                        "best_loss": opt_result.best_loss,
                    },
                )

            # accept: this attempt is the winner. Attach prior_attempts,
            # freeze, emit stage_done, exit the attempt loop.
            winner = candidate.model_copy(update={"prior_attempts": prior_attempts})
            results.append(winner)
            memory.completed_stages.append(winner)
            for name in stage.variables_include:
                if name not in opt_result.best_params:
                    continue
                value = opt_result.best_params[name]
                memory.frozen[name] = float(value)
                memory.frozen_by_stage[name] = stage.id
            _emit(
                "stage_done",
                stage,
                index,
                {"result": _dump_stage_result(winner)},
            )
            break

    return results


def _dump_stage_result(result: StageResult) -> dict:
    """Serialize a StageResult for on-disk artifacts and SSE payloads
    with two step-6-specific rules:

    1. When prior_attempts is empty, drop the key entirely so single-
       attempt runs produce byte-identical result.json to pre-step-6.
       Scoped pop (only this key) — NOT exclude_defaults, which would
       strip every other None-defaulted field and break past-run replay.

    2. When prior_attempts is populated, replace each entry with a lean
       summary (attempt_index, seed_used, best_loss, verdict.next_action,
       verdict.reason) instead of the full nested StageResult. The full
       tree stays reachable by re-reading result.json off disk if a
       future feature needs it, but the SSE + on-disk payload stay under
       ~3× the pre-step-6 size.
    """
    payload = result.model_dump(mode="json")
    prior = payload.get("prior_attempts") or []
    if not prior:
        payload.pop("prior_attempts", None)
        return payload
    payload["prior_attempts"] = [
        {
            "attempt_index": i,
            "best_loss": (pa.get("optimization_result") or {}).get("best_loss"),
            "verdict": (
                {
                    "next_action": (pa.get("verdict") or {}).get("next_action"),
                    "reason": (pa.get("verdict") or {}).get("reason"),
                }
                if pa.get("verdict") is not None
                else None
            ),
        }
        for i, pa in enumerate(prior)
    ]
    return payload


def _judge_stage_or_fail_open(
    requirements: ParsedRequirements,
    stage: StageSpec,
    stage_objectives: list[str],
    frozen_snapshot: dict[str, float],
    result: StageResult,
    runtime: LLMRuntimeConfig | None,
    completion_client: Any | None,
    judge: JudgeCallable | None,
    prior_attempts: list[StageResult],
) -> StageVerdict:
    """Run the step-5 stage judge, or synthesize a placeholder verdict.

    ``runtime is None`` is the fast-path signal: no LLM configured (or
    lattice+beam supplied without a prompt), so the orchestrator must
    NOT call the judge. Returns the placeholder verdict inline; the
    caller pattern (annotation-only) means downstream freeze + skip logic
    is unaffected by the verdict content in step 5.

    ``prior_attempts`` is the same-stage retry history so far (empty on the
    first attempt). Threaded into the judge so it can reason about whether
    another retry is likely to help — a stage whose prior_attempts already
    show plateaued best_loss should get an ``accept`` vote instead of
    burning further budget.

    A judge exception (network failure, malformed JSON, validation error)
    fails open: the stage still accepts, the verdict records the error
    string so it surfaces in the UI, and the plan keeps running. The same
    contract sparse-eval's LLM judge uses.
    """
    if runtime is None or judge is None:
        return _placeholder_verdict("no LLM configured; stage judge skipped")
    try:
        return judge(
            requirements=requirements,
            stage=stage,
            stage_objectives=stage_objectives,
            frozen_snapshot=dict(frozen_snapshot),
            result=result,
            config=runtime,
            completion_client=completion_client,
            prior_attempts=list(prior_attempts),
        )
    except Exception as exc:  # noqa: BLE001 — fail-open by design
        detail = repr(exc)
        if len(detail) > 400:
            detail = detail[:400] + "..."
        return _placeholder_verdict(f"stage judge failed: {detail}")


def _resolve_starting_lattice(
    stage: StageSpec, base_lattice: LatticeDesign, memory: StageMemory
) -> LatticeDesign:
    """Determine which lattice this stage's optimizer starts from.

    ``starting_lattice_from=None`` → reset to ``base_lattice`` (the run's
    initial lattice). ``starting_lattice_from=<prior_id>`` → use that
    prior stage's ``tuned_lattice``. The :class:`StagePlan` validator
    guarantees the reference is to a prior stage; missing tuned_lattice
    (e.g. a prior stage that skipped) falls back to ``base_lattice``.
    """
    if stage.starting_lattice_from is None:
        return base_lattice
    for prior in memory.completed_stages:
        if (
            prior.stage_id == stage.starting_lattice_from
            and prior.tuned_lattice is not None
        ):
            return prior.tuned_lattice
    return base_lattice


def _fail_stage_1_and_skip_rest(
    plan: StagePlan,
    exc: Exception,
    emit: Callable[[StageEvent, StageSpec, int, dict], None],
) -> list[StageResult]:
    first = plan.stages[0]
    result = StageResult(stage_id=first.id, status="failed", error=repr(exc))
    results: list[StageResult] = [result]
    emit(
        "stage_failed",
        first,
        0,
        {"result": result.model_dump(mode="json"), "error": repr(exc)},
    )
    for i, stage in enumerate(plan.stages[1:], start=1):
        skipped = StageResult(stage_id=stage.id, status="skipped")
        results.append(skipped)
        emit(
            "stage_skipped",
            stage,
            i,
            {"reason": f"prior stage {first.id} failed: {exc!r}"},
        )
    return results


def _skip_remaining(
    stages: list[StageSpec],
    start_index: int,
    failed_stage_id: str,
    results: list[StageResult],
    memory: StageMemory,
    emit: Callable[[StageEvent, StageSpec, int, dict], None],
    reason: str | None = None,
) -> None:
    # Default reason preserves the pre-step-6 wording for the failed-path
    # callers so their SSE payloads stay byte-identical; the abort branch
    # passes its own reason so users see "aborted by judge" instead of
    # "failed".
    resolved_reason = (
        reason if reason is not None else f"prior stage {failed_stage_id} failed"
    )
    for j, later in enumerate(stages[start_index:], start=start_index):
        skipped = StageResult(stage_id=later.id, status="skipped")
        results.append(skipped)
        memory.completed_stages.append(skipped)
        emit(
            "stage_skipped",
            later,
            j,
            {"reason": resolved_reason},
        )
