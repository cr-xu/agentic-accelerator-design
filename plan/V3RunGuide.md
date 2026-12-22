# Run and audit V3

## 1. Run the offline check

From the repository root, use the existing environment or install the pinned environment with `uv sync --dev`. The following commands create a fresh audit directory. Keep it to replay the result and reuse the input files.

```sh
mkdir -p runs
audit_dir=$(mktemp -d "$PWD/runs/v3-audit.XXXXXX")
uv run pytest -q --basetemp "$audit_dir/artifacts" \
  tests/test_fast_path_end_to_end.py::test_confirmed_dashboard_run_scores_native_bunch_length \
  tests/test_fast_path_end_to_end.py::test_tracking_preserves_distinct_profiles_with_equal_moments \
  tests/test_orchestrator.py::test_final_lattice_is_scored_against_all_confirmed_objectives
find "$audit_dir" -name report.md -o -name user.lte -o -name user_beam.pkl
```

The first test makes the dashboard's preview and confirmation requests through FastAPI, sets a four-evaluation budget per attempt and reloads the completed run through the replay endpoint. It exercises the original uploaded line and a second case where the judge requests a longer exit drift. The test supplies the objective code and redesign decision locally. Cheetah and Xopt execute both lines. The test compares the exit rms bunch length in metres with the independently recorded exit reading and the report metric. The quadrupole line is a data-flow check and has little leverage on bunch length.

The second test sends two distributions with the same 6D covariance and different longitudinal profiles through the upload reader and a 0.25 m drift. It compares all tracked particle coordinates with direct Cheetah tracking, including when the sampling count for generated beams differs from the upload's particle count. The third test runs two stages with shared knobs and checks both confirmed residuals against the final lattice.

To open the offline run in the dashboard, use the saved run directory as the history root in the same shell.

```sh
report_file=$(find "$audit_dir" -type f -name report.md -print -quit)
uv run aad serve --host localhost --port 8080 --runs-dir "$(dirname "$(dirname "$report_file")")"
```

## 2. Try the dashboard

1. Configure the project LLM in `.env` as described in the [README](../README.md#configure-an-llm). Start the local server from the repository root.

   ```sh
   AAD_RUN_MODE=dev AAD_EXECUTION_BACKEND=local uv run aad serve --host localhost --port 8080 --runs-dir runs
   ```

2. Open [the dashboard](http://localhost:8080). For a first run, upload the `user.lte` and `user_beam.pkl` produced by the offline check. Enter “Minimize the horizontal rms beam size at the exit. Report the exit size in metres.” This tests a general observable with quadrupole knobs that can change it. Optimization starts on the selected uploaded line using the actual particles. A stage judge may request a redesign. The activity feed and report identify the replacement and the reason. The run stores both element sequences in redesigns.json.
3. Review the parsed beam, objective, constraints and available elements. Confirm the request. If using the advanced variable controls, specify the knob, bounds and an in-range initial value. A declared objective override takes precedence over the confirmed objective list. The initial sparse pass runs before the dashboard asks for the optimization budget. Try a budget of 6 for the first run. That budget applies to each stage attempt.
4. Open the stage panel and inspect the executable residual. For the example prompt, check the physical field used at the exit, units and minimization direction. Compare the seed and recommended values. Reopen the finished run from history to verify replay.
5. To exercise topology design, start a new run with the same beam file and omit the lattice. Specify the observable, allowed hardware and any real limits, for example “Minimize the horizontal rms beam size at the exit using drifts and exactly two quadrupoles.” This also exercises the live planner and judge. Inspect the proposed lattice and the simulated result separately.

An uploaded particle beam is authoritative on confirmation. To change that distribution, supply a different file. Described beams use the Cheetah sampler. Periodic calculations use Elegant's matched optics. Elegant's current optics adapter cannot verify particle-by-particle tracking of an upload.

## 3. Audit a run

The confirmed run has its own ID. Use its directory under the selected runs directory. The preview has a separate ID.

| File | What to check |
| --- | --- |
| `run_meta.json`, `requirements.json` | Input paths, run seed, effective objectives and constraints |
| `lattice.json`, `stage_plan.json` | Element sequence, objective indices and explicitly scoped knobs |
| `redesigns.json` | For each attempted redesign, check the judge's reason, outcome, prior lattice and any adopted replacement. |
| `objective_program.json` | Source, rationale and residual keys for the confirmed request |
| `stages/<id>/objective_program.json` | Source and keys used by this stage |
| `stages/<id>/result.json` | Actual optimization problem, limits, initial and best residuals, tuned lattice, exit observables and verdict |
| Final stage's `result.json` | `confirmed_residuals` re-evaluates the whole request on the final lattice. Earlier stages may have used different knob values. |
| `optimization.json`, `best_solution.json` | Terminal-stage evaluation history, Pareto points and recommended settings |
| `report.json`, `report.md` | Stage metrics and narrative. A residual can be normalized or squared; read the source before interpreting its value as a measurement. |

Sequential stages can change the same settings. The dashboard improvement status summarizes the terminal optimization. Use the final confirmed residuals to check earlier objectives on the delivered lattice.

For the offline case, compare `optimization.json → best_losses.bunch_length_m`, the stage's `exit_observables.sigma_tau_m`, and the `bunch_length_m` metric in `report.json`. For a live run, the model chooses its residual keys and formula.

For a held-out benchmark, record the framework revision and working-tree diff, model, prompt, inputs and scoring rubric before running. Set `AAD_OBJECTIVE_MEMORY_DIR` to a fresh directory if evaluating without examples from prior runs. Keep the reference solution and evaluator in the benchmark materials. The offline checks above use independent transport problems.

## RF element conventions

Use radians for `phase_rad` and its optimization bounds. For an accelerating cavity, zero is on crest and π/3 gives half the crest energy gain. For a transverse deflecting cavity, zero is the zero crossing and zero tilt gives a horizontal kick. The adapter converts accelerating phase to degrees and deflecting phase to turns for Cheetah 0.8.1. Cheetah tracks particles through the deflector, but its analytical `r16_m` is unavailable from that element onward. Use a tracked beam observable if you need a downstream objective.

Elegant `RFDF` import and export use one centered kick and convert the framework phase to Elegant's cosine convention. Inspect the import warnings when the source file specifies other kick counts or extra RFDF properties.

## Selecting a beamline and describing a Gaussian source

Upload the Elegant file and choose a named LINE before starting. When the file has several definitions and no USE directive, the dashboard asks you to select one. The API accepts the same choice as `lattice_line` alongside `lattice_file_path`. Send it in both the preview and confirmation requests.

For a Gaussian source you can preview the spatial profile with unknown entrance optics. In the profile editor, an RMS radius means √⟨x²+y²⟩ for a centered round beam. A 1 mm RMS radius gives 0.7071 mm RMS in each plane. Specify per-plane widths in the prompt if that is your convention. A 1 ps RMS duration gives cσₜ = 0.2998 mm. To track this profile, enter the particle species, kinetic energy and two RMS divergences. This source model assumes zero position–angle correlations, zero dispersion and, if omitted, zero energy spread. You can upload a particle distribution for a correlated source.

For a transport line, the requirements card shows Cheetah as the optimization backend. Elegant may also appear as the verifier. After confirming the requirements in dev mode, submit the evaluation budget to start the optimizer. For a joint spectrometer run, enter a single objective in the advanced objective override: “Minimize the horizontal RMS spot size at the exit divided by the absolute Cheetah r16_m, with a second residual for squared fractional macroparticle loss.” This keeps both residuals in one optimization stage. The r16_m field measures the linear horizontal screen response to a fractional change in entrance momentum, including for a monoenergetic beam. Use the advanced variable controls to specify the search intervals for the two quadrupoles.
