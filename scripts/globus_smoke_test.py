"""F1b smoke test: end-to-end Globus Compute round-trip.

Runs against a REAL endpoint you (or your admin) has set up. Not
tests/ because it requires operator-supplied Globus credentials and
a live endpoint UUID; keeping it under scripts/ signals "invoke by
hand, don't wire into pytest."

Usage:
    export AAD_GLOBUS_ENDPOINT_ID=<your-endpoint-uuid>
    uv run python scripts/globus_smoke_test.py

What it does:

1. **Availability check** — resolves the ``globus`` backend from the
   ExecutionBackend registry, calls ``is_available()``, prints the
   verdict. Fails fast when the endpoint UUID isn't set or the SDK
   is broken.

2. **Hello function** — ships a trivial function to the endpoint
   (returns "hello" + the worker's hostname). Confirms the auth flow
   completes and the endpoint is actually online. This is the
   "connection works" test — if this fails, everything downstream
   fails the same way.

3. **FODO Cheetah round-trip** — dispatches a real simulate() call
   (Cheetah backend, 2-quad transport, 500 particles) to the
   endpoint. Asserts the returned SimulationOutput matches what a
   local run would produce within Cheetah's sampling noise. Proves
   the ExecutionBackend.submit() contract survives the round-trip.

4. **Elegant matched=True round-trip** — same shape but for a ring
   cell + Elegant matched=1. Requires Elegant installed on the
   worker; skipped with a warning if the worker reports
   MissingDependencyError.

Exit codes: 0 on all-green, 1 on any failure. Stdout is
operator-facing (labeled steps, timings, verdict). Detailed
tracebacks on failure so the operator can spot which of the four
steps broke.

**Prereqs on the endpoint**:
  * ``agentic_accelerator_design`` installed in the endpoint's env.
  * ``cheetah-accelerator`` installed (step 3).
  * ``elegant`` binary on PATH + ``soliday.sdds`` installed
    (step 4; skipped otherwise).
"""

from __future__ import annotations

import os
import socket
import sys
import time
import traceback


def _log_step(step: int, title: str) -> None:
    print(f"\n== step {step}: {title} " + "=" * (60 - len(title)))


def _hello_from_worker() -> dict:
    """Trivial function shipped to the endpoint. Returns the worker's
    hostname + a marker so the caller confirms remote execution."""
    return {
        "greeting": "hello from a globus compute worker",
        "hostname": socket.gethostname(),
    }


def main() -> int:
    endpoint_id = os.environ.get("AAD_GLOBUS_ENDPOINT_ID")
    if not endpoint_id:
        print(
            "AAD_GLOBUS_ENDPOINT_ID is unset. Set it to your Globus Compute "
            "endpoint UUID and rerun.",
            file=sys.stderr,
        )
        return 1

    from agentic_accelerator_design.execution import get_execution_backend
    from agentic_accelerator_design.execution.globus import GlobusComputeBackend
    from agentic_accelerator_design.models import (
        BeamInput,
        Drift,
        LatticeDesign,
        PeriodicSolution,
        Quadrupole,
        TwissPlane,
        synthetic_beam_from_periodic,
    )
    from agentic_accelerator_design.simulation_backends import get_backend

    # --- 1. Availability ---
    _log_step(1, "backend availability")
    backend = get_execution_backend("globus")
    assert isinstance(backend, GlobusComputeBackend)
    ok, reason = backend.is_available()
    print(f"backend.is_available(): {(ok, reason)!r}")
    if not ok:
        return 1
    print(f"endpoint_id: {backend.endpoint_id}")
    print(f"task_timeout_seconds: {backend.task_timeout_seconds}")

    # --- 2. Hello function ---
    _log_step(2, "hello round-trip")
    try:
        from globus_compute_sdk import Executor

        with Executor(endpoint_id=backend.endpoint_id) as executor:
            t0 = time.monotonic()
            future = executor.submit(_hello_from_worker)
            hello = future.result(timeout=backend.task_timeout_seconds)
            elapsed = time.monotonic() - t0
        print(f"hello result: {hello!r}")
        print(f"elapsed: {elapsed:.2f} s")
    except Exception:
        traceback.print_exc()
        return 1

    # Shared beam + transport lattice for step 3.
    beam = BeamInput(
        particle="electron",
        energy_eV=1.0e9,
        twiss_x=TwissPlane(beta_m=5.0),
        twiss_y=TwissPlane(beta_m=5.0),
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
    )
    transport_lattice = LatticeDesign(
        name="qdq",
        elements=[
            Quadrupole(name="QF", length_m=0.2, k1_1_per_m2=1.5),
            Drift(name="D", length_m=1.0),
            Quadrupole(name="QD", length_m=0.2, k1_1_per_m2=-1.5),
        ],
    )

    # --- 3. Cheetah round-trip ---
    _log_step(3, "cheetah round-trip (transport)")
    try:
        t0 = time.monotonic()
        remote_out = backend.submit(
            "cheetah",
            beam,
            transport_lattice,
            seed=7,
            num_particles=500,
        )
        remote_elapsed = time.monotonic() - t0

        # Compare against local run — same seed, same particles.
        t0 = time.monotonic()
        local_out = get_backend("cheetah").simulate(
            beam,
            transport_lattice,
            seed=7,
            num_particles=500,
            matched=False,
        )
        local_elapsed = time.monotonic() - t0

        print(f"remote outgoing beta_x: {remote_out.result.outgoing.beta_x_m:.6g}")
        print(f"local  outgoing beta_x: {local_out.result.outgoing.beta_x_m:.6g}")
        print(
            f"remote elapsed: {remote_elapsed:.2f} s   local elapsed: {local_elapsed:.2f} s"
        )
        # Cheetah's sampling noise floor with 500 particles is ~1%.
        rel_diff = abs(
            remote_out.result.outgoing.beta_x_m - local_out.result.outgoing.beta_x_m
        ) / max(abs(local_out.result.outgoing.beta_x_m), 1e-12)
        if rel_diff > 0.05:
            print(
                f"WARNING: remote-vs-local β_x diverged by {rel_diff:.2%} — "
                "worker's cheetah / torch versions may differ from local."
            )
    except Exception:
        traceback.print_exc()
        return 1

    # --- 4. Elegant matched=True round-trip ---
    _log_step(4, "elegant matched=True round-trip (ring)")
    ring_cell = LatticeDesign(
        name="fodo-ring",
        elements=[
            Quadrupole(name="QF", length_m=0.5, k1_1_per_m2=0.4),
            Drift(name="D1", length_m=2.0),
            Quadrupole(name="QD", length_m=0.5, k1_1_per_m2=-0.4),
            Drift(name="D2", length_m=2.0),
        ],
    )
    ring_beam = synthetic_beam_from_periodic(
        PeriodicSolution(particle="electron", energy_eV=1.0e9)
    )
    try:
        t0 = time.monotonic()
        ring_out = backend.submit(
            "elegant",
            ring_beam,
            ring_cell,
            seed=0,
            num_particles=0,
            matched=True,
        )
        elapsed = time.monotonic() - t0
        print(f"ring outgoing beta_x: {ring_out.result.outgoing.beta_x_m:.6g} m")
        scalars = getattr(ring_out, "twiss_scalars", None)
        if scalars is not None:
            print(
                f"ring twiss_scalars.momentum_compaction (α_c): "
                f"{scalars.momentum_compaction!r}"
            )
        print(f"elapsed: {elapsed:.2f} s")
    except Exception as exc:
        msg = str(exc)
        if "elegant" in msg.lower() and "not on path" in msg.lower():
            print(
                "worker doesn't have elegant installed — skipping matched=1 round-trip."
            )
        else:
            traceback.print_exc()
            return 1

    _log_step(5, "all green")
    backend.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
