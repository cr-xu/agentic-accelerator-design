"""LiteLLM-backed lattice design planner."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from .config import LLMRuntimeConfig
from .models import LatticeDesign, ParsedRequirements, RetryAttempt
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
    return (
        "Schema:\n"
        f"{json.dumps(schema, indent=2)}\n\n"
        "Requirements:\n"
        f"{requirements.model_dump_json(indent=2)}"
    )


def _build_retry_prompt(
    requirements: ParsedRequirements, prior_attempts: list[RetryAttempt]
) -> str:
    parts = [_build_user_prompt(requirements), "\nPRIOR ATTEMPTS THAT FAILED:"]
    for attempt in prior_attempts:
        parts.append(
            f"\nAttempt {attempt.attempt_index} "
            f"(sim_status={attempt.sim_status}):"
            f"\n  Lattice: {attempt.lattice.model_dump_json()}"
            f"\n  Failure reason: {attempt.verdict_reason}"
        )
    parts.append(
        "\nProduce a NEW LatticeDesign that addresses the failure(s) above. "
        "Make meaningful topology changes (different element kinds, different "
        "counts, different ordering, different drift lengths, different "
        "polarities) — do NOT just resubmit a near-identical lattice with "
        "tweaked strengths, since the optimizer already tries that space."
    )
    return "\n".join(parts)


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


def design_lattice_with_constraint_retry(
    requirements: ParsedRequirements,
    config: LLMRuntimeConfig,
    completion_client: CompletionClient | None = None,
    prior_attempts: list[RetryAttempt] | None = None,
    max_constraint_retries: int = 2,
) -> tuple[LatticeDesign, list[str]]:
    """Design a lattice, re-calling the planner up to N times on constraint violations.

    Returns (final_lattice, remaining_violations) so the caller can decide
    whether to proceed and warn or abort when violations persist.
    """
    constraints = derive_lattice_constraints(requirements)
    attempts: list[RetryAttempt] = list(prior_attempts or [])

    design, attempts = _design_lattice_handling_validation(
        requirements, config, completion_client, attempts
    )
    violations = check_lattice_against_constraints(design, constraints)
    if not violations:
        return design, []

    for retry_idx in range(max_constraint_retries):
        synthetic_prior = RetryAttempt(
            attempt_index=(len(attempts) + 1),
            lattice=design,
            sim_status="ok",
            verdict_reason=(
                "Lattice violates the user's hard structural constraints: "
                + "; ".join(violations)
                + ". Produce a NEW lattice that exactly satisfies these counts/kinds. "
                "Constraints derived from the constraints / available_elements "
                "lists are NOT optional even if you think they reduce design "
                "quality — comply first, the verdict LLM judges feasibility "
                "afterward."
            ),
            verdict_confidence="high",
        )
        attempts = attempts + [synthetic_prior]
        design, attempts = _design_lattice_handling_validation(
            requirements, config, completion_client, attempts
        )
        violations = check_lattice_against_constraints(design, constraints)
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
