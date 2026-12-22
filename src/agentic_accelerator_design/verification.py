"""Cross-backend verification of a tuned lattice.

Runs the verifier backend on the same lattice the primary backend just
optimized, compares outgoing Twiss, and returns a VerificationSummary.
Never raises — every failure mode surfaces through summary.status /
summary.error so the caller can log and continue.

The verifier and primary backends come from a VerificationPlan (built
by plan_verification), which is today constructed deterministically
from RunConfig but is the seam an LLM verdict step can later replace
to choose backends per stage.
"""

from __future__ import annotations

import math
from typing import Literal

from .models import (
    BeamInput,
    LatticeDesign,
    SimulationResult,
    VerificationPlan,
    VerificationSummary,
)
from .run_config import RunConfig, should_verify
from .simulation import simulate_design

# Thresholds picked to be forgiving of Cheetah's particle-sample noise
# (~2% at 2000 particles) while still catching real physics disagreement.
_GOOD_BETA_REL = 0.05
_GOOD_ALPHA_ABS = 0.10
_POOR_BETA_REL = 0.25


def plan_verification(
    config: RunConfig,
    *,
    stage_label: str = "post-optimization",
    periodic: bool = False,
) -> VerificationPlan:
    """Decide what to verify with which backends for this run.

    Deterministic today (Cheetah primary, Elegant verifier, gated on
    run mode). This is the seam a future LLM verdict step will replace
    to produce per-stage plans; downstream consumers already accept
    whatever VerificationPlan lands.

    ``periodic=True`` marks a ring / matched-Twiss run (see
    ``plan/BackendChoice.md``). Elegant is the primary and Cheetah CAN'T
    verify — it has no closed-orbit solver — so ``should_run`` is forced
    False. A future ring path could verify against an independent Elegant
    run with different settings, or against an analytic solution for
    well-known cells; for now we skip verification and record the reason.
    """
    if periodic:
        return VerificationPlan(
            should_run=False,
            primary_backend="elegant",
            verifier_backend="elegant",  # nominal; no second backend runs
            stage_label=stage_label,
            reason=(
                "periodic run — Cheetah has no closed-orbit solver; "
                "no second backend available to verify against"
            ),
        )
    run_it = should_verify(config)
    if config.verify_override is not None:
        reason = f"verify_override={config.verify_override} (explicit caller override)"
    else:
        reason = f"default policy for mode={config.mode!r}"
    return VerificationPlan(
        should_run=run_it,
        primary_backend="cheetah",
        verifier_backend="elegant",
        stage_label=stage_label,
        reason=reason,
    )


def compute_verification(
    beam: BeamInput,
    lattice: LatticeDesign,
    primary_result: SimulationResult,
    plan: VerificationPlan,
) -> VerificationSummary:
    """Verify the primary backend's result by re-running with the plan's verifier."""
    primary_backend = plan.primary_backend
    verifier_backend = plan.verifier_backend

    if beam._particle_beam is not None and verifier_backend == "elegant":
        return VerificationSummary(
            primary_backend=primary_backend,
            verifier_backend=verifier_backend,
            status="skipped",
            agreement="unknown",
            error="Elegant optics mode cannot verify tracking of the uploaded distribution.",
        )
    try:
        verifier_result = simulate_design(beam, lattice, backend=verifier_backend)
    except Exception as exc:
        return VerificationSummary(
            primary_backend=primary_backend,
            verifier_backend=verifier_backend,
            status="failed",
            agreement="unknown",
            error=f"{verifier_backend} raised in simulate(): {exc}",
        )

    if verifier_result.status != "ok":
        return VerificationSummary(
            primary_backend=primary_backend,
            verifier_backend=verifier_backend,
            status="failed",
            verifier_result=verifier_result,
            warnings=list(verifier_result.warnings),
            agreement="unknown",
            error=verifier_result.error
            or f"{verifier_backend} returned status={verifier_result.status!r}",
        )

    diffs = _compare_outgoing_twiss(primary_result, verifier_result)
    length_diff = abs(primary_result.total_length_m - verifier_result.total_length_m)
    agreement = _classify_agreement(diffs, verifier_result.warnings)

    return VerificationSummary(
        primary_backend=primary_backend,
        verifier_backend=verifier_backend,
        status="ok",
        verifier_result=verifier_result,
        outgoing_beta_x_rel_diff=diffs["beta_x_rel"],
        outgoing_beta_y_rel_diff=diffs["beta_y_rel"],
        outgoing_alpha_x_abs_diff=diffs["alpha_x_abs"],
        outgoing_alpha_y_abs_diff=diffs["alpha_y_abs"],
        total_length_abs_diff_m=length_diff,
        agreement=agreement,
        warnings=list(verifier_result.warnings),
    )


def _compare_outgoing_twiss(
    primary: SimulationResult, verifier: SimulationResult
) -> dict[str, float | None]:
    """Relative β diffs and absolute α diffs at the lattice exit."""
    p, v = primary.outgoing, verifier.outgoing
    return {
        "beta_x_rel": _rel_diff(p.beta_x_m, v.beta_x_m),
        "beta_y_rel": _rel_diff(p.beta_y_m, v.beta_y_m),
        "alpha_x_abs": _abs_diff(p.alpha_x, v.alpha_x),
        "alpha_y_abs": _abs_diff(p.alpha_y, v.alpha_y),
    }


def _rel_diff(primary: float, verifier: float) -> float | None:
    if not (math.isfinite(primary) and math.isfinite(verifier)):
        return None
    if primary == 0.0:
        return None if verifier == 0.0 else float("inf")
    return abs(verifier - primary) / abs(primary)


def _abs_diff(primary: float, verifier: float) -> float | None:
    if not (math.isfinite(primary) and math.isfinite(verifier)):
        return None
    return abs(verifier - primary)


def _classify_agreement(
    diffs: dict[str, float | None], warnings: list[str]
) -> Literal["good", "questionable", "poor", "unknown"]:
    """Bucket the two backends' agreement into good/questionable/poor."""
    betas = [diffs["beta_x_rel"], diffs["beta_y_rel"]]
    alphas = [diffs["alpha_x_abs"], diffs["alpha_y_abs"]]

    # If any diff couldn't be computed (NaN/Inf), the disagreement is real
    # and unbounded — call it poor rather than pretending we got lucky.
    if any(d is None or not math.isfinite(d) for d in betas + alphas):
        return "poor"
    if max(betas) > _POOR_BETA_REL:
        return "poor"
    # Any fallback-warning ("cavity → DRIF") means Elegant intentionally
    # tracked a different lattice; the numbers may agree by coincidence
    # but we shouldn't badge it "good".
    if warnings:
        return "questionable"
    if max(betas) <= _GOOD_BETA_REL and max(alphas) <= _GOOD_ALPHA_ABS:
        return "good"
    return "questionable"
