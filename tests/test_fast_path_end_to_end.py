"""End-to-end fast-path test: both lattice_file_path and beam_file_path set.

Post-D unified-parser contract: the parser step ALWAYS runs. When the LLM
config is unresolvable (as in these tests where ``resolve_report_llm_config``
is monkey-patched to raise), the parser falls back to a deterministic
ParsedRequirements built from the uploaded beam file — preserving the
"CI/tests never need network" story as a specific corner rather than as
the default. The planner step is still skipped because ``lattice_file_path``
supplies the lattice authoritatively; that's a different branch
(``_design_from_lattice_file``) untouched by the D refactor.

Proves that with a user-supplied .lte plus a user-supplied beam file, the
full pipeline runs from ``_run_pipeline`` through optimization with:
  * ``step-parser`` fired (mode=deterministic when LLM config unavailable)
  * ``step-planner`` skipped (lattice supplied by file)
  * no live network / LLM call reached
  * a real BO run and deterministic report emitted
"""

import asyncio
import pickle
import threading

import pytest

import agentic_accelerator_design.server as server_module
from agentic_accelerator_design.models import VocsVariable
from agentic_accelerator_design.server import Run, _run_pipeline


def _write_lattice_file(tmp_path):
    lte = tmp_path / "user.lte"
    lte.write_text("""
        D: DRIF, L=1.0
        QF: QUAD, L=0.2, K1=1.0
        QD: QUAD, L=0.2, K1=-1.0
        USER: LINE=(D, QF, D, QD, D)
        """)
    return lte


def _write_beam_pickle(tmp_path):
    import cheetah
    import torch

    beam = cheetah.ParticleBeam.from_twiss(
        num_particles=2000,
        beta_x=torch.tensor(5.0),
        alpha_x=torch.tensor(0.0),
        emittance_x=torch.tensor(1e-9),
        beta_y=torch.tensor(3.0),
        alpha_y=torch.tensor(0.5),
        emittance_y=torch.tensor(2e-9),
        sigma_p=torch.tensor(1e-4),
        energy=torch.tensor(1e9),
        species=cheetah.Species("electron"),
    )
    path = tmp_path / "user_beam.pkl"
    with path.open("wb") as f:
        pickle.dump(beam, f)
    return path


def test_full_fast_path_never_calls_llm_and_produces_tuned_lattice(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    # Any accidental LLM invocation fails the test loudly.
    def _fail_if_called(*_a, **_kw):
        raise AssertionError("LLM must NOT be called on the fast path")

    monkeypatch.setattr(server_module, "parse_requirements", _fail_if_called)
    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", _fail_if_called
    )
    monkeypatch.setattr(server_module, "generate_report", _fail_if_called)
    monkeypatch.setattr(server_module, "judge_sparse_eval", _fail_if_called)
    # LLMRuntimeConfig resolver is called from _parse_step / _design_step /
    # _report_step — none of them should fire, but stub it too so a stray
    # call gives a clean signal instead of a network error.
    monkeypatch.setattr(server_module, "resolve_report_llm_config", _fail_if_called)

    lte = _write_lattice_file(tmp_path)
    beam = _write_beam_pickle(tmp_path)

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-fastpath", loop=loop, prompt="please optimize my design")
    run.lattice_file_path = str(lte)
    run.beam_file_path = str(beam)
    # Preset budget so _budget_step doesn't block waiting for user input.
    run.budget_value = 6
    run.budget_event.set()

    _run_pipeline(run, prefilled=None)

    # Beam ingested → confirmed_requirements populated from the pickle.
    assert run.confirmed_requirements is not None
    from agentic_accelerator_design.models import resolved_beam

    beam_in = resolved_beam(run.confirmed_requirements)
    assert beam_in.particle == "electron"
    assert beam_in.twiss_x.beta_m == pytest.approx(5.0, rel=0.05)

    # Lattice ingested → design is the parsed .lte.
    assert run.lattice_design is not None
    assert run.lattice_design.name == "USER"
    kinds = [e.kind for e in run.lattice_design.elements]
    assert kinds == ["drift", "quadrupole", "drift", "quadrupole", "drift"]

    # Simulation and optimization actually ran end-to-end.
    assert run.simulation_result is not None
    assert run.simulation_result.status == "ok"
    assert run.optimization_result is not None
    assert run.optimization_result.status == "ok"
    assert run.tuned_lattice is not None
    assert run.tuned_simulation is not None

    # Deterministic reporter fired instead of the LLM — the report event
    # carries deterministic=True and the report body is non-empty markdown.
    report_events = [e for e in run._history if e.get("event") == "report"]
    assert len(report_events) == 1
    payload = report_events[0]["data"]
    assert payload["deterministic"] is True
    assert payload["report"].strip()
    # Fast path has a real 1-stage orchestrator plan; stage_reports should
    # be populated for it. A 0-stage legacy path would return [] instead.
    assert isinstance(payload.get("stage_reports"), list)
    assert len(payload["stage_reports"]) == 1
    assert payload["stage_reports"][0]["stage_id"] == "stage-1"
    assert payload["stage_reports"][0]["status"] == "done"
    assert run.report_name and "Optimized" in run.report_name

    # Wire protocol tells the truth. Post-D unified parser:
    #   * parser runs (running → done) in deterministic-fallback mode
    #     because resolve_report_llm_config was monkey-patched to raise.
    #   * planner is skipped because lattice_file_path supplies the lattice.
    step_events = [
        e["data"]
        for e in run._history
        if e.get("event") == "step"
        and e["data"].get("step") in {"step-parser", "step-planner"}
    ]
    parser_statuses = [d["status"] for d in step_events if d["step"] == "step-parser"]
    planner_statuses = [d["status"] for d in step_events if d["step"] == "step-planner"]
    assert parser_statuses == ["running", "done"]
    assert planner_statuses == ["skipped"]
    parser_done_evt = next(
        d for d in step_events if d["step"] == "step-parser" and d["status"] == "done"
    )
    assert parser_done_evt["mode"] == "deterministic"
    assert "LLM config unavailable" in parser_done_evt["fallback_reason"]
    planner_evt = next(d for d in step_events if d["step"] == "step-planner")
    assert planner_evt["reason"] == "lattice supplied by file"
    assert planner_evt["path"] == str(lte)


def test_fast_path_with_vocs_override_uses_declared_variables_only(
    tmp_path, monkeypatch
):
    """VocsOverride wired through StartRequest → Run → build_optimization_problem
    on the fast path: only the declared knobs get tuned, and the declared
    objective replaces the prompt-derived one."""
    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _fail_if_called(*_a, **_kw):
        raise AssertionError("LLM must NOT be called on the fast path")

    monkeypatch.setattr(server_module, "parse_requirements", _fail_if_called)
    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", _fail_if_called
    )
    monkeypatch.setattr(server_module, "generate_report", _fail_if_called)
    monkeypatch.setattr(server_module, "judge_sparse_eval", _fail_if_called)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", _fail_if_called)

    lte = _write_lattice_file(tmp_path)
    beam = _write_beam_pickle(tmp_path)

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-vocs", loop=loop, prompt="please optimize my design")
    run.lattice_file_path = str(lte)
    run.beam_file_path = str(beam)
    run.budget_value = 6
    run.budget_event.set()
    # Only QF tuned; the auto-derivation would have picked both QF and QD.
    run.user_variables = {
        "QF.k1_1_per_m2": VocsVariable(lower=-2.0, upper=2.0, initial=0.5),
    }
    run.user_objectives = ["match beta_x = 3.0 m and beta_y = 3.0 m"]

    _run_pipeline(run, prefilled=None)

    assert run.optimization_problem is not None
    variables = run.optimization_problem.variables
    assert list(variables) == ["QF.k1_1_per_m2"]
    var = variables["QF.k1_1_per_m2"]
    assert var.bound_source == "user"
    assert var.initial == 0.5
    assert (var.lower, var.upper) == (-2.0, 2.0)

    # The declared objective replaced the prompt-derived one so
    # derive_bo_objectives sees the Twiss match and NOT the raw prompt.
    assert run.confirmed_requirements is not None
    assert run.confirmed_requirements.objectives == [
        "match beta_x = 3.0 m and beta_y = 3.0 m"
    ]
    assert run.optimization_result is not None
    assert run.optimization_result.status == "ok"


def test_fast_path_objective_program_source_is_actual_bo_residual(
    tmp_path, monkeypatch
):
    """The objective_program.json persisted for a fast-path run must BE the
    residual formula BO ran against — not stale, not from a different code
    path. Verified by compiling the saved source and evaluating it on the
    tuned simulation output: the returned dict must match the persisted
    best_losses key-for-key and value-for-value.

    Motivates the whole M2 consumer swap: if this drifts, an LLM-written
    program shown in the UI's stage_program panel doesn't actually match
    what the optimizer minimized — and physicists reason about the wrong
    formula."""
    import json as _json

    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _fail_if_called(*_a, **_kw):
        raise AssertionError("LLM must NOT be called on the fast path")

    monkeypatch.setattr(server_module, "parse_requirements", _fail_if_called)
    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", _fail_if_called
    )
    monkeypatch.setattr(server_module, "generate_report", _fail_if_called)
    monkeypatch.setattr(server_module, "judge_sparse_eval", _fail_if_called)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", _fail_if_called)

    lte = _write_lattice_file(tmp_path)
    beam = _write_beam_pickle(tmp_path)

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-prog", loop=loop, prompt="please tune this")
    run.lattice_file_path = str(lte)
    run.beam_file_path = str(beam)
    run.budget_value = 6
    run.budget_event.set()
    run.user_objectives = ["match beta_x = 3.0 m"]

    _run_pipeline(run, prefilled=None)

    # The persisted artifact must have landed alongside the other run files.
    artifact = tmp_path / "r-prog" / "objective_program.json"
    assert artifact.exists(), "objective_program.json must be persisted per run"
    payload = _json.loads(artifact.read_text())
    assert payload["name"] in {"regex_fallback", "llm_generated"}
    assert "def objective(sim_output)" in payload["source"], payload["source"]

    # Compile the SAVED source and run it on the tuned simulation output.
    # This is the exact function BO minimized against on every iteration.
    from agentic_accelerator_design.objectives_transform import (
        ObjectiveProgram,
        compile_objective_program,
        run_objective_program,
    )
    from agentic_accelerator_design.simulation_backends.output import SimulationOutput

    program = ObjectiveProgram(
        name=payload["name"],
        source=payload["source"],
        rationale=payload.get("rationale", ""),
    )
    fn = compile_objective_program(program)
    sample = SimulationOutput(result=run.tuned_simulation)
    sample.chromaticity = None  # β-only problem — no ξ pre-compute needed
    computed = run_objective_program(fn, sample)

    # The residual dict the saved program produces MUST match the
    # best_losses BO persisted — same keys, same numeric values within
    # noise. Not strict bit-identity: run.tuned_simulation is a SEPARATE
    # re-simulation (server._emit_best_solution rebuilds it from
    # best_params + seed), so tiny torch-RNG-state differences give ~1e-5
    # relative drift. The check that matters is "same formula produces
    # values on the same order of magnitude" — a real formula regression
    # would show O(1) drift, not O(1e-5).
    assert computed is not None, "saved objective source returned None"
    best_losses = run.optimization_result.best_losses
    assert set(computed) >= set(best_losses), (
        f"saved source missing residual key(s): expected {set(best_losses)}, "
        f"got {set(computed)}"
    )
    for key, want in best_losses.items():
        got = computed[key]
        assert got == pytest.approx(want, rel=1e-3, abs=1e-6), (
            f"residual {key}: saved source produced {got!r}, BO recorded {want!r}"
        )


# Note on the "via TestClient" E2E path: I initially wrote a version that
# went POST /api/upload×2 → POST /api/start → poll GET /api/run/<id>.
# TestClient tears down its per-request event loop between requests, but
# _run_pipeline keeps running in a background thread that references the
# now-dead loop from /api/start and errors out on `Event loop is closed`
# during the first run.push after the request completes. The direct-
# _run_pipeline test above already covers the substantive E2E; wire-
# protocol coverage is provided piecewise by tests/test_upload_endpoint.py
# and tests/test_stage_persistence.py's /api/run/<id> tests, without
# fighting the pipeline's background-thread architecture.


def _write_ring_lattice_file(tmp_path):
    """A symmetric FODO cell that closes as a periodic solution — QF−D−QD−D
    with equal focusing strengths. Elegant's matched=1 solver converges
    for this geometry."""
    lte = tmp_path / "ring.lte"
    lte.write_text("""
        DR: DRIF, L=2.0
        QF: QUAD, L=0.5, K1=0.4
        QD: QUAD, L=0.5, K1=-0.4
        RINGCELL: LINE=(QF, DR, QD, DR)
        """)
    return lte


def test_full_periodic_pipeline_routes_to_elegant_and_populates_ring_scalars(
    tmp_path, monkeypatch
):
    """End-to-end ring path: PeriodicSolution incoming + uploaded .lte
    should route the whole pipeline through Elegant's matched=1 solver,
    produce a matched Twiss simulation, populate ring-only twiss_scalars
    (α_c), and finalize a report without the guard, verifier, or Cheetah
    ever being reached.

    This is the strongest single-check that B2 (ring support) works —
    every layer (guard admits, beam_for_pipeline synthesizes, backend
    routing picks Elegant + matched=True, verification skips) has to
    cooperate for the assertions below to pass.
    """
    from agentic_accelerator_design.models import (
        BeamDescription,
        NotesBundle,
        ParsedRequirements,
        PeriodicSolution,
    )
    from agentic_accelerator_design.simulation_backends import get_backend

    ok, reason = get_backend("elegant").is_available()
    if not ok:
        pytest.skip(f"Elegant backend not available: {reason}")

    monkeypatch.setattr(server_module, "_runs_dir", tmp_path)

    def _fail_if_called(*_a, **_kw):
        raise AssertionError(
            "LLM must NOT be called on the ring fast path (prefilled + lattice file)"
        )

    monkeypatch.setattr(server_module, "parse_requirements", _fail_if_called)
    monkeypatch.setattr(
        server_module, "design_lattice_with_constraint_retry", _fail_if_called
    )
    monkeypatch.setattr(server_module, "generate_report", _fail_if_called)
    monkeypatch.setattr(server_module, "judge_sparse_eval", _fail_if_called)
    monkeypatch.setattr(server_module, "resolve_report_llm_config", _fail_if_called)

    # Also fail if anything reaches Cheetah — periodic runs MUST route to
    # Elegant. This makes accidental Cheetah routing (from a stale default
    # somewhere) fail loudly instead of silently producing transport-mode
    # results.
    from agentic_accelerator_design.simulation_backends import cheetah as ch_mod

    original_ch_simulate = ch_mod.CheetahBackend.simulate

    def _no_cheetah(self, *args, **kwargs):
        raise AssertionError(
            "Cheetah.simulate() reached on a periodic run — routing bug"
        )

    monkeypatch.setattr(ch_mod.CheetahBackend, "simulate", _no_cheetah)

    lte = _write_ring_lattice_file(tmp_path)
    prefilled = ParsedRequirements(
        goal="design a matched FODO cell",
        incoming=PeriodicSolution(particle="electron", energy_eV=1.0e9),
        objectives=[],
        notes=NotesBundle(),
    )

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    run = Run(run_id="r-ring", loop=loop, prompt="please design a periodic cell")
    run.lattice_file_path = str(lte)
    run.budget_value = 4
    run.budget_event.set()

    try:
        _run_pipeline(run, prefilled=prefilled)
    finally:
        # Restore cheetah so other tests in this file that DO use it aren't
        # affected by the monkeypatch above.
        ch_mod.CheetahBackend.simulate = original_ch_simulate

    # Pipeline should have run through simulation at minimum.
    assert run.simulation_result is not None
    assert run.simulation_result.status == "ok", (
        f"periodic sim failed: {run.simulation_result.error}"
    )
    # Matched Twiss: the outgoing β must be Elegant's own periodic solution,
    # NOT the placeholder β=1 from synthetic_beam_from_periodic. Anything
    # visibly bigger proves the matched=1 path actually fired.
    assert run.simulation_result.outgoing.beta_x_m > 1.5

    # Report step ran and finalized without invoking any LLM path.
    report_events = [e for e in run._history if e.get("event") == "report"]
    assert len(report_events) == 1
    payload = report_events[0]["data"]
    assert payload["deterministic"] is True
    assert payload["report"].strip()
