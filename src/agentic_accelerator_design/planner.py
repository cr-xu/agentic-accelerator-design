"""LiteLLM-backed lattice design planner."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from .config import LLMRuntimeConfig
from .models import LatticeDesign, ParsedRequirements, RetryAttempt, is_periodic_run
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]

_SYSTEM_PROMPT = (
    "You design particle accelerator lattices. Given a parsed design "
    "request, produce a LatticeDesign JSON object conforming to the "
    "provided JSON Schema. Read 'goal' for the user's overall intent and "
    "'objectives' (a free-text list) for what the downstream optimizer will "
    "be scored on — pick a topology that lets those objectives be reached. "
    "The legacy 'notes.lattice' free text and 'notes.goal' may add context "
    "when present. Each element is tagged with a 'kind' discriminator "
    "(drift, quadrupole, sextupole, octupole, dipole, solenoid, cavity, "
    "hcor, vcor, monitor, marker). "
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
    "TUNABILITY — Quadrupoles, Sextupoles, Solenoids, and Correctors are tuned "
    "by default: if you do not emit bounds, the optimizer derives a "
    "physics-conservative range from beam rigidity (Bρ = E/c) and nominal "
    "hardware ceilings (e.g. ±30 T/m for a quad gradient). Emit explicit "
    "'<field>_min' / '<field>_max' only when physics or hardware motivates a "
    "tighter or asymmetric range — polarity preservation (e.g. both min and max "
    "positive to keep a focusing quad focusing), a known saturation limit, a "
    "mechanical or power-supply constraint mentioned in the constraints list, "
    "or an explicit user instruction. Dipoles (bend_angle_rad) and Cavities "
    "(voltage_V, phase_rad) have NO physics default — they are tuned only if "
    "you emit both min and max for that field; otherwise they stay fixed. "
    "Bound fields per kind: Quadrupole.k1_1_per_m2 (k1_1_per_m2_min, _max); "
    "Sextupole.k2_1_per_m3 (k2_1_per_m3_min, _max); Solenoid.k_1_per_m "
    "(k_1_per_m_min, _max); Dipole.bend_angle_rad (bend_angle_rad_min, _max); "
    "HorizontalCorrector/VerticalCorrector.angle_rad (angle_rad_min, _max); "
    "Cavity.voltage_V (voltage_V_min, _max) and Cavity.phase_rad (phase_rad_min, _max). "
    "Any initial value you set must lie inside any bounds you emit. "
    "SEXTUPOLE PLACEMENT — Sextupoles correct chromaticity only where the "
    "horizontal dispersion η_x is non-zero (the kick scales as k2·η_x·δp/p). "
    "Place Sextupoles AFTER a Dipole or inside a known dispersive section. "
    "A Sextupole sitting in a drift-only region or before any bend has no "
    "effect on chromaticity and the optimizer will drop its k2 from the "
    "BO variable set with a visible warning. "
    "PHYSICS-INFORMED TOPOLOGY — before choosing the element sequence, "
    "reason about which physics the objectives actually need, and reject the "
    "goal as infeasible-with-current-elements if the required physics has no "
    "element that provides it. Common patterns: "
    "(a) DISPERSION GENERATION — non-zero η_x only appears downstream of a "
    "Dipole (or a chain of them). A goal that requires dispersion (matching "
    "η_x → nonzero, correcting chromaticity, momentum resolution / R_16 "
    "spectrometry, chicane R_56 for bunch compression) MUST include at least "
    "one Dipole. If the user forbids dipoles and asks for dispersive physics, "
    "state this in an emitted Marker's name (e.g. 'INFEASIBLE_NO_BEND') and "
    "still emit a best-effort lattice — the judge will vote abort_plan. "
    "(b) CHICANE — bunch compression uses a symmetric 4-bend structure "
    "(dipole, dipole, dipole, dipole with alternating angles: +θ, −θ, −θ, +θ) "
    "separated by drifts. R_56 scales roughly with the drift lengths between "
    "the outer and inner dipole pairs. When the goal names 'bunch "
    "compression', 'chirp', or 'R_56', emit a chicane structure. "
    "(c) ACHROMAT — dispersion cancellation across a section uses a "
    "symmetric multi-dipole layout (double-bend or triple-bend achromat) with "
    "quadrupoles between the dipoles arranged to zero out η_x and η'_x at "
    "the exit. When the goal names 'achromat' or 'dispersion cancellation', "
    "emit ≥2 dipoles with a quadrupole triplet between each pair. "
    "(d) MATCHED CELL / RING CLOSURE — for periodic/ring designs (see the "
    "PERIODIC MODE block below when the request is periodic), the lattice's "
    "one-turn geometry must close: sum of all Dipole.bend_angle_rad values "
    "must equal 2π for a full ring, or 2π/N for a single cell of an N-cell "
    "ring. Emit dipole angles consistent with the geometry the user names "
    "('7-BA cell', 'FODO cell for a 12-cell ring', etc.). The matched Twiss "
    "and tunes are solved for by Elegant — you don't need to match β/α at "
    "the cell boundary yourself, only ensure the geometry closes. "
    "(e) FODO — the workhorse cell for stable focusing: alternating "
    "focusing/defocusing quadrupoles (QF, drift, QD, drift) sized so the "
    "phase advance per cell is around π/2 (90°) for good acceptance. When "
    "the user names 'FODO' or asks for a periodic transport line, emit that "
    "shape; drift lengths and quad strengths let the optimizer land the tune. "
    "(f) DAMPING PARTITIONS — radiation damping in a ring redistributes "
    "cooling among (x, y, δ) via partitions (Jx + Jy + JΔ = 4 for a "
    "separated-function ring). Combined-function dipoles or interspersed "
    "gradient dipoles shift the partitions. When the goal names 'damping "
    "time' targets or an equilibrium ε_x, prefer a lattice with pure dipoles "
    "so Jx ≈ 1 and Jδ ≈ 2 (the standard baseline); combined-function "
    "modifications are a follow-on if the target isn't reachable. "
    "USER-SPECIFIED CONSTRAINTS — read the 'constraints' list (free-text "
    "entries such as 'exactly two quadrupoles', 'no dipoles', 'FODO topology', "
    "'total length < 5 m') and the 'available_elements' list (element-kind "
    "names such as 'quadrupole', 'drift') and satisfy them exactly. If "
    "available_elements is non-empty, do not introduce any kind outside that "
    "list (drift and marker are always implicitly allowed as sequencing/"
    "labeling elements). A downstream validator will reject lattices that "
    "violate these counts / forbidden kinds / allowed-kinds and force a "
    "re-plan, so non-compliance only wastes your own retries. If a "
    "constraint makes the physics objectives unreachable, still respect it — "
    "the planner's job is to comply, the verdict LLM will judge feasibility "
    "afterward. "
    "Return ONLY a JSON object — no markdown fences, no commentary."
)


_PERIODIC_MODE_BLOCK = (
    "PERIODIC MODE — this request has no incoming beam. The lattice you emit "
    "will be executed through Elegant's `&twiss_output matched=1` closed-orbit "
    "+ matched-Twiss solver (see plan/BackendChoice.md). What that means for "
    "your design:\n"
    "  • The lattice must CLOSE geometrically — the sum of all Dipole.bend_angle_rad "
    "values must equal 2π for a full ring, or 2π/N for a single N-fold-symmetric "
    "cell (read the goal for N; '7-BA cell of a 12-cell ring' → single cell with "
    "bend_angle_rad summing to 2π/12).\n"
    "  • DO NOT try to match β/α/η at the entrance — there is no entrance beam. "
    "Elegant computes the matched Twiss from the closed-orbit + one-turn matrix. "
    "Objectives that reference entrance β / α will be silently ignored.\n"
    "  • Ring-native objectives are available once matched=1 runs: tunes (ν_x, ν_y), "
    "chromaticities (ξ_x, ξ_y — natural chromaticity BEFORE sextupole correction), "
    "momentum compaction (α_c), equilibrium emittance (ε_x^0), energy loss per turn "
    "(U_0), damping times (τ_x, τ_y, τ_δ). All populate on sim_output.twiss_scalars "
    "for LLM-written objective functions to read.\n"
    "  • For the lattice to have a real matched solution, the beta functions must "
    "stay finite (no unstable cell). A cell with |trace(M/2)| > 1 for the one-turn "
    "matrix M is unstable and Elegant will return status='failed'. Keep phase "
    "advance per cell well below π (per plane) — FODO strength around k ≈ 1/(f·L_cell) "
    "with f ≈ L_cell/√8 for a 90° cell is a safe starting point.\n"
    "  • Cheetah cannot run this lattice at all — the pipeline routes ring runs "
    "to Elegant exclusively (Cheetah has no closed-orbit solver). Verification is "
    "skipped because there's no second backend to cross-check.\n"
)


def design_lattice(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    prior_attempts: list[RetryAttempt] | None = None,
) -> LatticeDesign:
    client = completion_client or _load_litellm_completion()
    user_prompt = (
        _build_retry_prompt(requirements, prior_attempts)
        if prior_attempts
        else _build_user_prompt(requirements)
    )
    response = client(
        model=config.litellm_model,
        api_key=config.api_key,
        api_base=str(config.api_base),
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = _response_text(response)
    data = _extract_json(text)
    return LatticeDesign.model_validate(data)


def _build_user_prompt(requirements: ParsedRequirements) -> str:
    schema = LatticeDesign.model_json_schema()
    parts: list[str] = []
    # Periodic-run block goes FIRST — the physics constraints it declares
    # (must close, no entrance Twiss, tune-stability) shape the topology
    # decisions the LLM makes as it reads the schema + requirements below.
    if is_periodic_run(requirements):
        parts.append(_PERIODIC_MODE_BLOCK)
    parts.append(f"Schema:\n{json.dumps(schema, indent=2)}")
    parts.append(f"Requirements:\n{requirements.model_dump_json(indent=2)}")
    return "\n\n".join(parts)


def _build_retry_prompt(
    requirements: ParsedRequirements, prior_attempts: list[RetryAttempt]
) -> str:
    parts = [_build_user_prompt(requirements), "\nPRIOR ATTEMPTS THAT FAILED:"]
    for attempt in prior_attempts:
        parts.append(_format_prior_attempt(attempt))
    diff = _build_cross_attempt_diff(prior_attempts)
    if diff:
        parts.append(diff)
    parts.append(
        "\nProduce a NEW LatticeDesign that addresses the failure(s) above. "
        "Make meaningful topology changes (different element kinds, different "
        "counts, different ordering, different drift lengths, different "
        "polarities) — do NOT just resubmit a near-identical lattice with "
        "tweaked strengths, since the optimizer already tries that space. "
        "When a prior attempt shows a physics snapshot (residuals / "
        "observables / loss trace / objective rationale), reason about WHY "
        "the optimizer landed there — not just what the judge said — and let "
        "that shape which topology change you propose. When multiple "
        "attempts have snapshots and a CROSS-ATTEMPT COMPARISON block is "
        "present, treat it as evidence of the topology-space direction: if "
        "a residual improved across attempts, keep pushing in that "
        "direction; if it plateaued or got worse, the current family of "
        "topologies is exhausted for that residual — try a structurally "
        "different family."
    )
    return "\n".join(parts)


def _build_cross_attempt_diff(prior_attempts: list[RetryAttempt]) -> str:
    """Comparative per-residual + per-observable table across all
    prior attempts that carried physics snapshots. Fires only when
    ≥2 attempts have snapshots to compare — a single-attempt retry
    can't show a trajectory.

    Output shape: one line per residual / observable key showing its
    value across attempts (marking best-so-far), plus a one-line best-
    loss trajectory. Renderer keeps it token-cheap — no ANSI, no
    tables, just key=[v1, v2, v3 ✓best].

    Rendered ONLY for keys present in ≥2 attempts so a residual that
    only one attempt happened to expose (e.g., LLM changed the
    residual set mid-run) doesn't clutter the diff.
    """
    snapshotted = [a for a in prior_attempts if _has_physics_snapshot(a)]
    if len(snapshotted) < 2:
        return ""

    lines = [
        "\nCROSS-ATTEMPT COMPARISON (trajectory across the physics "
        "snapshots above):"
    ]

    # Best-loss trajectory — one line, always shown when we're rendering
    # the block. Marks the best-so-far row.
    losses = [a.best_loss for a in snapshotted]
    if any(v is not None for v in losses):
        best_i = _argmin_ignore_none(losses)
        loss_row = _fmt_trajectory_row(losses, best_i, better_is_lower=True)
        lines.append(f"  best_loss: {loss_row}")

    # Residual trajectory — one line per residual key present in ≥2
    # snapshots. Best-so-far marked by argmin.
    residual_trajs = _collect_key_trajectories(
        snapshotted, lambda a: a.residuals
    )
    for key, values in residual_trajs.items():
        best_i = _argmin_ignore_none(values)
        row = _fmt_trajectory_row(values, best_i, better_is_lower=True)
        lines.append(f"  residual[{key}]: {row}")

    # Observable trajectory — same shape. NOT marked with best-so-far
    # because "best" for an observable depends on the goal (a lower
    # β_x isn't better in a matching context; a higher tune ν might be
    # neither). Skip the marker and let the LLM interpret direction
    # from the goal + residuals context.
    obs_trajs = _collect_key_trajectories(
        snapshotted, lambda a: a.observables
    )
    for key, values in obs_trajs.items():
        row = _fmt_trajectory_row(values, best_i=None, better_is_lower=False)
        lines.append(f"  observable[{key}]: {row}")

    return "\n".join(lines)


def _has_physics_snapshot(attempt: RetryAttempt) -> bool:
    """True when the attempt carries at least one A2c physics field.
    Used to decide whether to include the attempt in cross-attempt
    diffs (sparse-eval retries built pre-optimization have no
    physics to compare)."""
    return any(
        v is not None
        for v in (
            attempt.best_loss,
            attempt.initial_loss,
            attempt.loss_trace_sample,
            attempt.residuals,
            attempt.observables,
        )
    )


def _collect_key_trajectories(
    attempts: list[RetryAttempt],
    getter: "Callable[[RetryAttempt], dict[str, float] | None]",
) -> dict[str, list[float | None]]:
    """For each key that appears in ≥2 attempts' dicts (via ``getter``),
    build a value trajectory across all attempts (None for attempts
    where the key wasn't present). Insertion order preserved so the
    rendered diff mirrors the physics-snapshot ordering the planner
    already sees."""
    key_first_seen: dict[str, int] = {}
    key_counts: dict[str, int] = {}
    for i, attempt in enumerate(attempts):
        d = getter(attempt) or {}
        for key in d:
            if key not in key_first_seen:
                key_first_seen[key] = i
            key_counts[key] = key_counts.get(key, 0) + 1
    # Keep keys present in ≥2 attempts, ordered by first appearance.
    keep = sorted(
        (k for k, n in key_counts.items() if n >= 2),
        key=lambda k: key_first_seen[k],
    )
    trajectories: dict[str, list[float | None]] = {}
    for key in keep:
        trajectories[key] = [
            (getter(a) or {}).get(key) for a in attempts
        ]
    return trajectories


def _argmin_ignore_none(values: list[float | None]) -> int | None:
    """Index of the min value, skipping None entries. Returns None
    when every entry is None."""
    best_i: int | None = None
    best_v: float | None = None
    for i, v in enumerate(values):
        if v is None:
            continue
        if best_v is None or v < best_v:
            best_v = v
            best_i = i
    return best_i


def _fmt_trajectory_row(
    values: list[float | None],
    best_i: int | None,
    *,
    better_is_lower: bool,
) -> str:
    """Render a trajectory as ``[v1, v2, v3 ✓best]``. None entries
    show as ``n/a``. best_i marks that position with ✓best when
    provided (loss / residual trajectories); observable rows pass
    None to skip the marker since "best" is goal-dependent.

    ``better_is_lower`` currently only shapes the ✓best label; if a
    future consumer wants ↑ / ↓ arrows relative to attempt-1 that
    would go here."""
    del better_is_lower  # reserved for a future arrow render; see docstring
    cells: list[str] = []
    for i, v in enumerate(values):
        if v is None:
            cell = "n/a"
        else:
            cell = f"{v:.4g}"
        if best_i is not None and i == best_i:
            cell = f"{cell} ✓best"
        cells.append(cell)
    return "[" + ", ".join(cells) + "]"


def _format_prior_attempt(attempt: RetryAttempt) -> str:
    """Render one RetryAttempt for the retry prompt. Base fields
    (attempt index, lattice JSON, verdict reason) are always shown;
    the optional physics-snapshot fields (A2c) are shown as a
    ``Physics snapshot:`` block ONLY when the corresponding attempt
    populated them — sparse-eval retries (built before optimization
    runs) skip the physics block entirely.

    Residuals and observables are rendered as key=value dumps rather
    than free text so the framework stays observables-agnostic: any
    LLM-defined residual name ('momentum_resolution', a custom
    physicist-invented metric) surfaces directly rather than being
    reformatted through a hardcoded field list.
    """
    lines = [
        f"\nAttempt {attempt.attempt_index} "
        f"(sim_status={attempt.sim_status}):",
        f"  Lattice: {attempt.lattice.model_dump_json()}",
        f"  Failure reason: {attempt.verdict_reason}",
    ]
    physics_bits: list[str] = []
    if attempt.initial_loss is not None or attempt.best_loss is not None:
        physics_bits.append(
            f"Loss: initial={_fmt_loss(attempt.initial_loss)} → "
            f"best={_fmt_loss(attempt.best_loss)}"
        )
    if attempt.loss_trace_sample:
        trace = ", ".join(f"{v:.3g}" for v in attempt.loss_trace_sample)
        physics_bits.append(f"Loss trace (downsampled): [{trace}]")
    if attempt.residuals:
        physics_bits.append(
            f"Best residuals BO minimized: {_fmt_kv(attempt.residuals)}"
        )
    if attempt.observables:
        physics_bits.append(
            f"Tuned-lattice observables: {_fmt_kv(attempt.observables)}"
        )
    if attempt.objective_program_rationale:
        physics_bits.append(
            f"Optimizer was scoring: {attempt.objective_program_rationale}"
        )
    if physics_bits:
        lines.append("  Physics snapshot:")
        for bit in physics_bits:
            lines.append(f"    - {bit}")
    return "\n".join(lines)


def _fmt_loss(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.4g}"


def _fmt_kv(d: dict[str, float]) -> str:
    """Render an observables / residuals dict as ``key=value`` pairs
    with .4g formatting — precise enough for a physicist to reason
    about while staying token-cheap. Preserves insertion order (Python
    3.7+ dict guarantee) so the planner sees fields in the order the
    server populated them, which is a physicist-friendly grouping
    (Twiss then dispersion then ξ etc.)."""
    return ", ".join(f"{k}={v:.4g}" for k, v in d.items())


_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_KIND_ALIASES = {
    "quadrupole": "quadrupole",
    "quad": "quadrupole",
    "qf": "quadrupole",
    "qd": "quadrupole",
    "sextupole": "sextupole",
    "sext": "sextupole",
    "octupole": "octupole",
    "oct": "octupole",
    "dipole": "dipole",
    "bend": "dipole",
    "bending magnet": "dipole",
    "solenoid": "solenoid",
    "cavity": "cavity",
    "rf cavity": "cavity",
    "drift": "drift",
    "horizontal corrector": "hcor",
    "h-cor": "hcor",
    "hcor": "hcor",
    "vertical corrector": "vcor",
    "v-cor": "vcor",
    "vcor": "vcor",
    "corrector": "_any_corrector",
}

# Named topologies expand to minimum element counts; planner may add drifts,
# BPMs, markers on top.
_TOPOLOGY_SIGNATURES = {
    "triplet": {"quadrupole": 3},
    "doublet": {"quadrupole": 2},
    "fodo": {"quadrupole": 2},
    "chicane": {"dipole": 4},
}


def extract_lattice_constraints(text: str | None) -> dict:
    """Regex-parse ONE free-text blob into exact_counts / forbidden_kinds / min_counts.

    The unit of input is a single string; ``derive_lattice_constraints``
    calls this once per entry in ``requirements.constraints`` and once for
    the legacy ``requirements.notes.lattice`` blob, then merges the results.
    Structured constraints move out of the caller into typed lists via the
    schema-relaxation pivot; the regex stays because each list entry is
    still free text (until an LLM transform replaces it, mirroring
    ``optimization.derive_bo_objectives``).
    """
    if not text:
        return {}
    text = text.lower()
    exact_counts: dict[str, int] = {}
    forbidden: list[str] = []
    min_counts: dict[str, int] = {}

    digits = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    kinds_pattern = r"([a-z][a-z\- ]*?)"
    for match in re.finditer(rf"(?:exactly\s+)?{digits}\s+{kinds_pattern}s?\b", text):
        n_str, kind_str = match.group(1), match.group(2).strip()
        n = int(n_str) if n_str.isdigit() else _NUMBER_WORDS.get(n_str)
        if n is None:
            continue
        kind = _KIND_ALIASES.get(kind_str.rstrip("s"))
        if kind is None or kind.startswith("_"):
            continue
        exact_counts[kind] = n

    for match in re.finditer(r"\bno\s+([a-z][a-z\- ]+?)s?\b", text):
        kind = _KIND_ALIASES.get(match.group(1).strip().rstrip("s"))
        if kind is not None and not kind.startswith("_"):
            forbidden.append(kind)
    for match in re.finditer(r"\bwithout\s+([a-z][a-z\- ]+?)s?\b", text):
        kind = _KIND_ALIASES.get(match.group(1).strip().rstrip("s"))
        if kind is not None and not kind.startswith("_"):
            forbidden.append(kind)

    for topology, signature in _TOPOLOGY_SIGNATURES.items():
        if re.search(rf"\b{topology}\b", text):
            for kind, count in signature.items():
                min_counts[kind] = max(min_counts.get(kind, 0), count)

    constraints: dict = {}
    if exact_counts:
        constraints["exact_counts"] = exact_counts
    if forbidden:
        constraints["forbidden_kinds"] = sorted(set(forbidden))
    if min_counts:
        constraints["min_counts"] = min_counts
    return constraints


def _normalize_available_element(text: str) -> str | None:
    """Loose element-kind name (e.g. 'quads', 'bend', 'dipole') → canonical
    kind that matches ``Element.kind``. Returns None when unrecognized so
    junk entries don't accidentally allow every kind through the checker."""
    if not text:
        return None
    token = text.strip().lower().rstrip("s")
    kind = _KIND_ALIASES.get(token)
    if kind is None or kind.startswith("_"):
        return None
    return kind


def derive_lattice_constraints(requirements: ParsedRequirements) -> dict:
    """Transform loose constraint text + available_elements into the typed
    constraint dict ``check_lattice_against_constraints`` consumes.

    Mirrors ``optimization.derive_bo_objectives`` — the important validation
    boundary between loose LLM-friendly input and structured executor input.
    Merges (a) each string in ``requirements.constraints``, (b) legacy
    ``requirements.notes.lattice`` (removed in commit 8), and (c) an
    ``allowed_kinds`` set from ``requirements.available_elements``.
    """
    merged: dict = {}

    def _merge(other: dict) -> None:
        if not other:
            return
        if "exact_counts" in other:
            merged.setdefault("exact_counts", {}).update(other["exact_counts"])
        if "forbidden_kinds" in other:
            merged.setdefault("forbidden_kinds", [])
            for kind in other["forbidden_kinds"]:
                if kind not in merged["forbidden_kinds"]:
                    merged["forbidden_kinds"].append(kind)
        if "min_counts" in other:
            current = merged.setdefault("min_counts", {})
            for kind, count in other["min_counts"].items():
                current[kind] = max(current.get(kind, 0), count)

    for entry in requirements.constraints:
        _merge(extract_lattice_constraints(entry))

    if requirements.notes is not None:
        _merge(extract_lattice_constraints(requirements.notes.lattice))

    allowed: list[str] = []
    for entry in requirements.available_elements:
        canonical = _normalize_available_element(entry)
        if canonical is not None and canonical not in allowed:
            allowed.append(canonical)
    if allowed:
        merged["allowed_kinds"] = allowed

    if merged.get("forbidden_kinds"):
        merged["forbidden_kinds"] = sorted(set(merged["forbidden_kinds"]))
    return merged


def check_lattice_against_constraints(
    lattice: LatticeDesign, constraints: dict
) -> list[str]:
    if not constraints:
        return []
    counts: dict[str, int] = {}
    for el in lattice.elements:
        counts[el.kind] = counts.get(el.kind, 0) + 1

    violations: list[str] = []
    for kind, expected in (constraints.get("exact_counts") or {}).items():
        actual = counts.get(kind, 0)
        if actual != expected:
            violations.append(
                f"user requested exactly {expected} {kind}{'s' if expected != 1 else ''}, "
                f"lattice has {actual}"
            )
    for kind in constraints.get("forbidden_kinds") or []:
        actual = counts.get(kind, 0)
        if actual > 0:
            violations.append(f"user forbade {kind}s but lattice contains {actual}")
    for kind, minimum in (constraints.get("min_counts") or {}).items():
        actual = counts.get(kind, 0)
        if actual < minimum:
            violations.append(
                f"user-specified topology requires at least {minimum} "
                f"{kind}{'s' if minimum != 1 else ''}, lattice has {actual}"
            )
    allowed = constraints.get("allowed_kinds")
    if allowed:
        # Drift and marker are always structurally OK — a planner that
        # emits a quads-only lattice still needs to sequence them with drifts.
        implicit = {"drift", "marker"}
        allowed_set = set(allowed) | implicit
        used_disallowed = sorted(set(counts) - allowed_set)
        for kind in used_disallowed:
            violations.append(
                f"lattice uses {counts[kind]} {kind}(s) but the user's "
                f"available_elements list restricts allowed kinds to "
                f"{sorted(set(allowed))}."
            )
    return violations


# Regex heuristics for the physics-sanity checker. Goal / objectives text
# gets lowercased before matching. These are intentionally NOT exhaustive
# — the physics checker's job is to catch obvious contradictions between
# what the goal asks for and what the emitted lattice can provide, not to
# replace the LLM's own physics reasoning. False positives here poison
# the retry loop, so keep the patterns tight and only match when a physics
# quantity is unambiguously named.
_DISPERSION_KEYWORDS = re.compile(
    r"\b(chromatic(?:ity)?|dispersion|eta[_\s]?x|momentum[\s-]?resolution|"
    r"r[_\s]?16|r[_\s]?56|bunch[\s-]?compress|chirp|spectrometer)\b",
    re.IGNORECASE,
)
_CHICANE_KEYWORDS = re.compile(
    r"\b(chicane|bunch[\s-]?compress|four[\s-]bend|r[_\s]?56)\b", re.IGNORECASE
)
_ACHROMAT_KEYWORDS = re.compile(
    r"\b(achromat(?:ic)?|dispersion[\s-]cancel|double[\s-]bend|triple[\s-]bend|"
    r"[0-9]+[\s-]?ba[\s-]?cell|[0-9]+[\s-]bend[\s-]?achromat)\b",
    re.IGNORECASE,
)
_RING_KEYWORDS = re.compile(
    r"\b(ring|storage[\s-]?ring|synchrotron|booster|damping[\s-]?ring)\b",
    re.IGNORECASE,
)


def check_lattice_against_physics(
    lattice: LatticeDesign, requirements: ParsedRequirements
) -> list[str]:
    """Physics-sanity checks between what the goal / objectives ask for and
    what the emitted lattice can actually provide. Companion to
    :func:`check_lattice_against_constraints` — that one catches
    user-specified structural constraints (counts, forbidden kinds);
    this one catches physics contradictions the LLM's topology missed.

    Each violation is a natural-language string the retry loop feeds back
    to the planner as a synthetic prior-attempt reason, so wording should
    tell the LLM WHY the check fired and WHAT topology change would fix it.

    Deliberately conservative: only fires when the goal / objectives text
    UNAMBIGUOUSLY names a physics quantity that requires a specific element
    class. A goal that says "match beta" doesn't trip any check here; a
    goal that says "correct chromaticity" trips the dispersion check
    because chromaticity correction requires a sextupole at nonzero η_x,
    which requires a dipole upstream.
    """
    violations: list[str] = []
    counts: dict[str, int] = {}
    for el in lattice.elements:
        counts[el.kind] = counts.get(el.kind, 0) + 1
    n_dipoles = counts.get("dipole", 0)

    goal_text = requirements.goal or ""
    objectives_text = " ".join(requirements.objectives or [])
    all_text = f"{goal_text}\n{objectives_text}"

    # (1) Dispersion-needing physics requires ≥1 dipole. Every downstream
    # quantity here (chromaticity, momentum resolution, R_16 spectrometry,
    # R_56 compression) needs nonzero η_x, which only exists downstream of
    # a bend. A sextupole in a drift-only lattice has k2 dropped from the
    # BO variable set with a warning — the run wastes evaluations before
    # anyone notices the topology can't achieve the goal.
    if n_dipoles == 0:
        m = _DISPERSION_KEYWORDS.search(all_text)
        if m is not None:
            violations.append(
                f"goal / objectives mention {m.group(0)!r}, which requires "
                "non-zero horizontal dispersion η_x — but the emitted lattice "
                "has NO Dipole elements, so η_x stays zero everywhere and the "
                "requested physics can't work. Add at least one Dipole upstream "
                "of the section where the objective is scored."
            )

    # (2) Chicane goals need ≥4 dipoles (alternating +θ, −θ, −θ, +θ). A
    # single dipole cannot compress a bunch; the compression comes from the
    # R_56 accumulated across the whole four-bend structure.
    if _CHICANE_KEYWORDS.search(all_text) and n_dipoles < 4:
        violations.append(
            "goal / objectives name a chicane / bunch-compression topology, "
            "which requires 4 dipoles in an alternating (+θ, −θ, −θ, +θ) "
            f"layout separated by drifts — emitted lattice has only {n_dipoles} "
            "dipole(s). Add dipoles to complete the four-bend structure."
        )

    # (3) Achromat goals need ≥2 dipoles for dispersion cancellation. Fewer
    # than 2 dipoles cannot cancel dispersion (a single bend generates it;
    # you need a second symmetric bend to close η_x back to zero).
    if _ACHROMAT_KEYWORDS.search(all_text) and n_dipoles < 2:
        violations.append(
            "goal / objectives name an achromat / dispersion-cancellation "
            "topology, which requires ≥2 dipoles arranged symmetrically to "
            f"cancel η_x at the section exit — emitted lattice has only "
            f"{n_dipoles} dipole(s). Add dipoles to complete the achromatic "
            "structure."
        )

    # (4) Ring goals (periodic incoming + explicit ring keyword) need ≥1
    # dipole for the geometry to close as a real ring. A periodic transport
    # line without ring-vocabulary in the goal (e.g. a repeating FODO
    # matching section) can legitimately have zero dipoles, so we only
    # trip this check when BOTH signals are present.
    if is_periodic_run(requirements) and _RING_KEYWORDS.search(all_text):
        if n_dipoles == 0:
            violations.append(
                "request is periodic AND the goal names a ring topology, but "
                "the emitted lattice has NO dipoles — a real ring must bend "
                "the beam around a closed geometry. Add dipoles whose bend "
                "angles sum to 2π (full ring) or 2π/N (single cell of an "
                "N-cell ring)."
            )
        else:
            total_bend = sum(
                float(el.bend_angle_rad or 0.0)
                for el in lattice.elements
                if el.kind == "dipole"
            )
            # Tolerance: 5% of the smallest reasonable cell (2π/50 ≈ 0.126 rad).
            # Below that, we can't distinguish "user meant a 50-cell ring" from
            # "user's angles happen to be small and non-closing" — err toward
            # not tripping.
            tol = 0.05 * (2 * 3.141592653589793 / 50)
            if total_bend < tol:
                violations.append(
                    "request is periodic AND the goal names a ring topology, "
                    f"but the emitted lattice's dipoles sum to only "
                    f"{total_bend:.4g} rad of bend — nowhere close to 2π/N for "
                    "any reasonable N. Elegant's matched=1 solver will fail "
                    "to close. Adjust dipole bend angles so the sum equals "
                    "2π (full ring) or 2π/N for the cell count the goal names."
                )

    return violations


MAX_VALIDATION_RETRIES = 3


def _design_lattice_handling_validation(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None,
    attempts: list[RetryAttempt],
) -> tuple[LatticeDesign, list[RetryAttempt]]:
    """Call design_lattice; on Pydantic ValidationError feed the error back to the
    planner as a synthetic prior attempt and retry. Bounded by MAX_VALIDATION_RETRIES
    so a persistently-malformed LLM doesn't burn the whole loop.

    Returns the design and the (possibly extended) attempts list. Raises if the
    planner can't produce a valid LatticeDesign within the retry budget.
    """
    working = list(attempts)
    last_error: ValidationError | None = None
    for _ in range(MAX_VALIDATION_RETRIES):
        try:
            design = design_lattice(
                requirements,
                config,
                completion_client,
                prior_attempts=working or None,
            )
            return design, working
        except ValidationError as exc:
            last_error = exc
            working = working + [_synthetic_attempt_for_validation_error(working, exc)]
    raise last_error  # type: ignore[misc]


def _synthetic_attempt_for_validation_error(
    prior: list[RetryAttempt], exc: ValidationError
) -> RetryAttempt:
    issues = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
    )
    placeholder = LatticeDesign(name="invalid_attempt", elements=[])
    reason = (
        "Previous LatticeDesign JSON failed schema validation: "
        + issues
        + ". Produce a NEW LatticeDesign that passes validation. Common pitfalls: "
        "min must be strictly less than max (never equal) for every *_min/_max "
        "field pair; initial values must lie strictly inside any bounds you set; "
        "every element kind requires its mandatory strength field (e.g. Sextupole "
        "needs k2_1_per_m3 OR gradient2_T_per_m2)."
    )
    return RetryAttempt(
        attempt_index=(len(prior) + 1),
        lattice=placeholder,
        sim_status="failed",
        verdict_reason=reason[:800],
        verdict_confidence="high",
    )


def _combined_violations(
    lattice: LatticeDesign,
    requirements: ParsedRequirements,
    constraints: dict,
) -> list[str]:
    """Merge user-constraint and physics-sanity violations into one list.

    Constraint violations first (the user's explicit "exactly two quads"
    is more load-bearing than an inferred physics rule), physics second.
    An empty list means the lattice is BOTH structurally compliant AND
    physically able to reach the goal.
    """
    return check_lattice_against_constraints(
        lattice, constraints
    ) + check_lattice_against_physics(lattice, requirements)


def design_lattice_with_constraint_retry(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    prior_attempts: list[RetryAttempt] | None = None,
    max_constraint_retries: int = 2,
) -> tuple[LatticeDesign, list[str]]:
    """Design a lattice, re-calling the planner up to N times on constraint
    violations OR physics-sanity violations.

    Two-tier validation loop:
      1. User-specified structural constraints (exact counts, forbidden
         kinds, allowed_kinds) from :func:`check_lattice_against_constraints`.
      2. Physics-sanity checks (dispersion needed → dipole required, ring
         goal → bend closure, etc.) from :func:`check_lattice_against_physics`.

    Both classes share the same retry budget — the LLM sees violations from
    either source as a unified failure reason and produces a new lattice.
    Returns (final_lattice, remaining_violations) so the caller can decide
    whether to proceed and warn or abort when violations persist.
    """
    constraints = derive_lattice_constraints(requirements)
    attempts: list[RetryAttempt] = list(prior_attempts or [])

    design, attempts = _design_lattice_handling_validation(
        requirements, config, completion_client, attempts
    )
    violations = _combined_violations(design, requirements, constraints)
    if not violations:
        return design, []

    for retry_idx in range(max_constraint_retries):
        synthetic_prior = RetryAttempt(
            attempt_index=(len(attempts) + 1),
            lattice=design,
            sim_status="ok",
            verdict_reason=(
                "Lattice violates the user's hard structural constraints "
                "OR the physics required by the stated goal: "
                + "; ".join(violations)
                + ". Produce a NEW lattice that resolves EVERY violation "
                "above. Structural constraints (exact counts / forbidden "
                "kinds / allowed kinds) are NOT optional — comply first. "
                "Physics violations mean the topology can't reach the goal "
                "as emitted — add or remove elements as directed (e.g. "
                "if the goal needs dispersion, add a Dipole; if ring closure "
                "fails, adjust bend angles to sum correctly)."
            ),
            verdict_confidence="high",
        )
        attempts = attempts + [synthetic_prior]
        design, attempts = _design_lattice_handling_validation(
            requirements, config, completion_client, attempts
        )
        violations = _combined_violations(design, requirements, constraints)
        if not violations:
            return design, []
    return design, violations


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
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError(
            "Lattice design requires `litellm`; run `uv sync`."
        ) from exc
    return completion
