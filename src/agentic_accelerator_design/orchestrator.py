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
            "stage_started", "stage_iter",
            "stage_done", "stage_failed", "stage_skipped"
        ],
        "payload": dict,        # per-event fields, see below
    }

Per-event ``payload``:

    stage_started: {"spec": StageSpec.model_dump(mode="json")}
    stage_iter:    <the iter dict run_optimization's on_iteration passes>
    stage_verdict: {"stage_id": str,
                    "verdict": StageVerdict.model_dump(mode="json")}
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
    resolved_beam,
)
from .objectives_transform import (
    ChromaticityMatch,
    FreeTextObjective,
    MinimizeFinalBeta,
    TwissMatch,
    TypedObjective,
)
from .optimization import (
    TUNABLE_FIELDS,
    apply_parameters,
    build_optimization_problem,
    run_optimization,
)
from .simulation import DEFAULT_NUM_PARTICLES, simulate_design

logger = logging.getLogger(__name__)

StageEvent = Literal[
    "stage_started",
    "stage_iter",
    "stage_verdict",
    "stage_done",
    "stage_failed",
    "stage_aborted",
    "stage_skipped",
]
OnStageEvent = Callable[[dict[str, Any]], None]

# TypedObjective.kind → element.kind that objective naturally tunes. Keyed
# on the pydantic discriminator string, not class identity, so a future
# LLM-derived kind can plug in without a runtime import cycle.
# MinimizeFinalBeta narrows to quadrupole today; when octupole/sextupole
# focusing becomes a first-class objective the mapping widens here.
_KIND_TO_ELEMENT_KIND: dict[str, str] = {
    "twiss_match": "quadrupole",
    "minimize_final_beta": "quadrupole",
    "chromaticity_match": "sextupole",
}


def derive_stage_plan(
    requirements: ParsedRequirements,
    typed_objectives: list[TypedObjective],
    lattice: LatticeDesign | None = None,
) -> StagePlan | None:
    """Deterministic one-per-scorable-objective plan derivation.

    Emits one :class:`StageSpec` per :class:`TwissMatch` /
    :class:`ChromaticityMatch` / :class:`MinimizeFinalBeta` in
    ``typed_objectives`` (order preserved), chained so each stage starts
    from the prior stage's tuned lattice.

    When ``lattice`` is provided, each stage's ``variables_include`` is
    populated from :func:`_variables_for_objective` — e.g. a Twiss/β
    objective tunes quadrupoles only, a chromaticity objective tunes
    sextupoles only. Passing ``lattice=None`` keeps includes empty (every
    stage tunes every derived variable), matching the pre-commit-6
    behavior for callers that haven't opted in yet.

    :class:`FreeTextObjective` entries are skipped with a warning — they
    contribute no scalar loss and using one as a stage's sole objective
    would silently fall back to the default-β objective at the executor.

    Returns ``None`` when no scorable objectives remain; the caller should
    fall back to the legacy single-optimization path.
    """
    del requirements  # unused today; the LLM planner in later steps will use it
    stages: list[StageSpec] = []
    for i, obj in enumerate(typed_objectives):
        if isinstance(obj, FreeTextObjective):
            logger.warning(
                "derive_stage_plan skipping FreeTextObjective at index %d "
                "(no scorable loss): %s",
                i,
                obj.description[:80],
            )
            continue
        stage_number = len(stages) + 1
        include: list[str] = []
        if lattice is not None:
            include = _variables_for_objective(lattice, obj)
        stages.append(
            StageSpec(
                id=f"stage-{stage_number}",
                description=_describe_typed_objective(obj),
                objectives=[i],
                variables_include=include,
                starting_lattice_from=(
                    f"stage-{stage_number - 1}" if stage_number > 1 else None
                ),
            )
        )
    if not stages:
        return None
    return StagePlan(derivation="one_per_objective", stages=stages)


def _variables_for_objective(lattice: LatticeDesign, obj: TypedObjective) -> list[str]:
    """Return the variable names (``<element>.<field>``) an objective
    naturally tunes, filtered to elements actually present on the lattice.

    Uses ``_KIND_TO_ELEMENT_KIND`` — a chromaticity objective returns
    sextupole knobs only, a Twiss/β objective returns quadrupole knobs
    only. Returns ``[]`` for objective kinds not in the map (defensive)
    so a downstream include filter falls open rather than raising.
    """
    kind = getattr(obj, "kind", None)
    element_kind = _KIND_TO_ELEMENT_KIND.get(kind)
    if element_kind is None:
        return []
    tunable = TUNABLE_FIELDS.get(element_kind, ())
    names: list[str] = []
    for el in lattice.elements:
        if el.kind != element_kind:
            continue
        for field in tunable:
            names.append(f"{el.name}.{field.name}")
    return names


def _describe_typed_objective(obj: TypedObjective) -> str:
    if isinstance(obj, TwissMatch):
        return "Match target Twiss"
    if isinstance(obj, ChromaticityMatch):
        return "Correct chromaticity"
    if isinstance(obj, MinimizeFinalBeta):
        return "Minimize final β"
    return ""


def _select_objectives_for_stage(
    typed_objectives: list[TypedObjective], indices: list[int]
) -> list[TypedObjective]:
    """Return the ``TypedObjective`` entries at the given indices, in order."""
    return [typed_objectives[i] for i in indices]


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
    typed_objectives: list[TypedObjective],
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
) -> list[StageResult]:
    """Sequentially drive each ``StageSpec``, feeding tuned lattices forward.

    Failure short-circuits: if any stage returns ``status='failed'`` (either
    from an exception raised by :func:`build_optimization_problem` or from
    :func:`run_optimization` reporting ``status='failed'``), the remaining
    stages are recorded as ``'skipped'`` and returned.

    ``stop_event`` is checked between stages AND passed into
    :func:`run_optimization` so a mid-stage stop halts the current Xopt
    loop immediately (not just at the stage boundary).

    :func:`resolved_beam` is called once at the top; if it raises (e.g. a
    :class:`PeriodicSolution` request with no solver yet) stage 1 is
    recorded as failed and later stages skip.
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
        beam = resolved_beam(requirements)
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
        stage_objectives = _select_objectives_for_stage(
            typed_objectives, stage.objectives
        )

        # Exclude frozen variables from this stage's search space so the
        # optimizer doesn't re-tune them. Frozen values are already baked
        # into starting_lattice above; the optimizer sees them as fixed.
        combined_exclude = list(stage.variables_exclude)
        for name in memory.frozen:
            if name not in combined_exclude:
                combined_exclude.append(name)

        _emit("stage_started", stage, index, {"spec": stage.model_dump(mode="json")})

        try:
            problem = build_optimization_problem(
                starting_lattice,
                requirements,
                user_variables=user_variables,
                typed_objectives=stage_objectives,
                include_variables=stage.variables_include or None,
                exclude_variables=combined_exclude or None,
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

        opt_result = run_optimization(
            problem=problem,
            beam=beam,
            lattice=starting_lattice,
            requirements=requirements,
            on_iteration=_on_iter,
            random_evaluations=random_evaluations,
            bayes_evaluations=bayes_evaluations,
            seed=seed,
            stop_event=stop_event,
            num_particles=num_particles,
            typed_objectives=stage_objectives,
        )

        if opt_result.status == "failed":
            result = StageResult(
                stage_id=stage.id,
                status="failed",
                problem=problem,
                optimization_result=opt_result,
                error=opt_result.error or "optimization returned status='failed'",
            )
            results.append(result)
            memory.completed_stages.append(result)
            _emit(
                "stage_failed",
                stage,
                index,
                {
                    "result": result.model_dump(mode="json"),
                    "error": result.error,
                },
            )
            _skip_remaining(plan.stages, index + 1, stage.id, results, memory, _emit)
            return results

        tuned_lattice = apply_parameters(starting_lattice, opt_result.best_params)
        tuned_sim = simulate_design(
            beam, tuned_lattice, seed=seed, num_particles=num_particles
        )
        result = StageResult(
            stage_id=stage.id,
            status="ok",
            problem=problem,
            optimization_result=opt_result,
            tuned_lattice=tuned_lattice,
            simulation_result=tuned_sim,
        )
        # Step-5 judge: annotate the result BEFORE freezing so a future
        # step-6 abort_plan verdict can veto the freeze without moving the
        # hook. Runtime=None (fast path) synthesizes a placeholder; a judge
        # exception fails open — the stage still accepts.
        result.verdict = _judge_stage_or_fail_open(
            requirements,
            stage,
            stage_objectives,
            memory.frozen,
            result,
            runtime,
            completion_client,
            judge,
        )
        _emit(
            "stage_verdict",
            stage,
            index,
            {"stage_id": stage.id, "verdict": result.verdict.model_dump(mode="json")},
        )
        # Step-6 abort branch: when the judge votes abort_plan, mark this
        # stage aborted, skip every remaining stage with an abort reason,
        # and DON'T freeze this stage's tuned params — a plan the judge
        # thinks is broken shouldn't corrupt memory.frozen for downstream
        # work. The tuned lattice/simulation stay populated on the aborted
        # StageResult so the reporter has real artifacts to render.
        # retry_same_stage lands in commit 2; it's currently treated as
        # accept here so a step-5 test suite that emits retry_same_stage
        # verdicts (there are none today) would not silently regress.
        if result.verdict is not None and result.verdict.next_action == "abort_plan":
            aborted = result.model_copy(update={"status": "aborted"})
            results.append(aborted)
            memory.completed_stages.append(aborted)
            _emit(
                "stage_aborted",
                stage,
                index,
                {
                    "result": aborted.model_dump(mode="json"),
                    "reason": result.verdict.reason,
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
        results.append(result)
        memory.completed_stages.append(result)
        # Freeze this stage's tuned variables so later stages don't
        # re-tune them (and their frozen values seed later starting
        # lattices via apply_parameters at the top of the loop).
        for name, value in opt_result.best_params.items():
            memory.frozen[name] = float(value)
            memory.frozen_by_stage[name] = stage.id
        _emit("stage_done", stage, index, {"result": result.model_dump(mode="json")})

    return results


def _judge_stage_or_fail_open(
    requirements: ParsedRequirements,
    stage: StageSpec,
    stage_objectives: list[TypedObjective],
    frozen_snapshot: dict[str, float],
    result: StageResult,
    runtime: LLMRuntimeConfig | None,
    completion_client: Any | None,
    judge: JudgeCallable | None,
) -> StageVerdict:
    """Run the step-5 stage judge, or synthesize a placeholder verdict.

    ``runtime is None`` is the fast-path signal: no LLM configured (or
    lattice+beam supplied without a prompt), so the orchestrator must
    NOT call the judge. Returns the placeholder verdict inline; the
    caller pattern (annotation-only) means downstream freeze + skip logic
    is unaffected by the verdict content in step 5.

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
