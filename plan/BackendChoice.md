# Backend Choice: Cheetah vs Elegant, Transport vs Ring

Design decisions covering which backend can handle which kind of accelerator problem, and how the pipeline chooses. Companion to `LongTermDesign.md`'s end-goal section on periodic / ring designs.

## The two backends

### Cheetah (`cheetah-accelerator` 0.8.1)

- **What it is**: differentiable particle-tracking library on PyTorch. Forward-tracks a sampled particle beam through a `Segment` of elements.
- **API surface used today**: `Segment` + all element types we care about (drift, quadrupole, sextupole, dipole, solenoid, cavity, hcor, vcor, monitor, marker).
- **Transfer matrix**: `Element.first_order_transfer_map(energy, species) -> 7×7` (physical 6×6 in top-left, Cheetah convention `(x, px, y, py, tau, p)` where `p = ΔE/(p₀c)`). Verified equivalent to Elegant's `R_16` on a drift-dipole-drift geometry to 6+ decimals (see `tests/test_backend_equivalence.py::test_backends_agree_on_r16_after_dipole_and_drift`).
- **Ring / periodic support**: **none.** No closed-orbit finder, no matched-Twiss solver, no one-turn analyzer built in. Everything expects an incoming beam and forward-tracks it.

### Elegant (APS accelerator code)

- **What it is**: subprocess-based accelerator simulator with a rich physics surface (nonlinear tracking, DA, momentum aperture, chromaticity, ...).
- **API surface used today**: `&run_setup`, `&twiss_output`, `&matrix_output`.
- **Ring / periodic support**: **native.** `&twiss_output matched=1` (Elegant's default!) solves for the closed orbit + one-turn matrix + matched Twiss and populates ring-only quantities (α_c, U₀, ε₀, damping times) that stay `None` on transport runs.
- **Transport support**: `&twiss_output matched=0` with user-supplied entrance β/α/η/η'.

## Policy: which backend runs which problem

| Problem shape | Primary | Verifier | Reason |
|---|---|---|---|
| Transport line, user beam | Cheetah | Elegant | Fast, differentiable; cross-check with Elegant catches physics regressions |
| Transport line, no user beam (should be rare) | — | — | Would be an ill-posed request today; parser should ask for a beam |
| Ring / periodic cell | Elegant (`matched=1`) | none | Cheetah can't do rings; there's no second backend to verify against |
| Optimization-only fast path (uploaded .lte + beam file) | Cheetah | Elegant | Same as transport |

## Ring / periodic detection

A run is periodic when `ParsedRequirements.incoming` is a `PeriodicSolution`. Today the LLM parser produces this for prompts naming rings, storage rings, achromat cells, or "periodic" / "matched" solutions (see `parser.py:31` prompt fragment).

The planner LLM (`planner.py:_build_user_prompt`) branches on `is_periodic_run(requirements)` and prepends a **PERIODIC MODE** block explaining the closure geometry constraint (`sum(bend_angle_rad) = 2π` for a full ring / `2π/N` for a single N-cell ring), the "don't try to match entrance β/α" rule (Elegant's `matched=1` solves for them), and the ring-native scalars that become available (α_c, U₀, ε₀, damping times). This makes the planner LLM produce lattices whose one-turn geometry actually closes — an unclosed lattice makes Elegant's matched solver return `status='failed'` with an unstable-tune warning.

`PeriodicSolution` carries the minimum reference-beam metadata Elegant needs:
- `particle` — for `p_central_mev` and element-strength conversions.
- `energy_eV` — same.

It intentionally has **no** Twiss / emittance fields. The point of matched=1 is that Elegant computes those from the closed orbit + one-turn matrix; supplying them would be ignored or misleading.

## What the code does with periodic runs

1. **Backend routing**: `simulate_design(..., matched=True)` routes to Elegant. Cheetah raises `NotImplementedError`. If the caller doesn't pass `matched`, both backends behave as before (transport mode).
2. **Elegant `.ele` generation**: `build_ele_body(..., matched=True)` emits `&closed_orbit` + `&twiss_output matched=1` and omits the entrance-Twiss lines.
3. **Unit conversions / planner physics**: use `synthetic_beam_from_periodic(source)` to fabricate a placeholder `BeamInput` whose particle + energy come from the periodic request. Twiss / emittance in the placeholder are dummy values and MUST NOT be read for physical decisions — anything that reads them for a periodic run is a bug.

## Why Cheetah gets rejected for rings (rather than a hand-rolled path)

Building a ring path in Cheetah is possible:
- Compute the one-turn matrix via `Segment.first_order_transfer_map(...)`
- Diagonalize to find the tune matrix
- Extract matched β, α from the eigenstructure
- Track a particle beam with those matched Twiss values

It's ~2 days of work. We haven't done it because:
1. Elegant handles rings natively and better (higher-order matched solutions, closed-orbit correction with `&closed_orbit`, symplectic tracking).
2. Cross-backend agreement is less valuable for rings than for transport — ring quantities like α_c and damping times don't have a Cheetah baseline to compare against.
3. Cheetah's original design brief was linac / transport for RL environments; adding a ring solver drifts from that.

Revisit if we grow a need for differentiable ring optimization (e.g., gradient-through-tune-space).

## What this doesn't yet cover

- **Auto-detection heuristics beyond the LLM parser** — a rule-based hint ("if goal mentions 'ring' / 'storage' / 'achromat' / 'cell', force periodic") would be a safety net when the LLM misclassifies.
- **Cross-backend agreement policy for periodic runs** — today we skip verification when there's no second backend. A future path could compare against an independent Elegant run with different tracking settings, or against a known analytical solution for well-known cells (e.g., FODO with rational tune).
- **Elegant nonlinear features on ring runs** — DA, momentum aperture, frequency map, chromaticity correction all become available in ring mode. Each is a separate parser + `&`-block emitter (tracked in the M3 roadmap).
- **Cheetah second-order transfer maps** (`second_order_transfer_map`) — currently unused; would unlock nonlinear coupling terms for transport runs.
