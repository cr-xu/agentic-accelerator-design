# V1 Demo Execution Plan

## Summary

Build a local Academy multi-agent demo for a fixed FODO Twiss-beta matching workflow. A CLI reads YAML, launches local Academy agents, validates structured data, builds Cheetah simulation metadata, generates Xopt VOCS/generator config, runs Bayesian optimization, and writes run artifacts plus an LLM-generated Markdown report.

V1 is intentionally narrow: one fixed FODO template, two quadrupole-strength variables, beta-only Twiss matching, local execution only, and no natural-language planning. The LLM path is used only for reporting in this milestone.

## Architecture

- CLI orchestrates local Academy agents through an Academy `Manager`; no remote, Globus, or federated execution in v1.
- `StaticPlannerAgent` reads request YAML and emits a validated fixed-FODO `DesignRequest`.
- `CheetahSimulationAgent` emits a serializable `SimulationSpec` with fixed-FODO lattice metadata. The executable Cheetah callable is rebuilt inside the optimization runner from the same validated request because Academy action payloads are serialized.
- `OptimizationConfigAgent` emits an `OptimizationSpec` with Xopt Expected Improvement generator settings and VOCS for beta-matching loss.
- `OptimizationRunnerAgent` runs Xopt against the Cheetah evaluator and emits a `ResultRecord`.
- `LLMReporterAgent` uses LiteLLM to summarize the `ResultRecord` into Markdown.
- Future LLM switches are config-only at agent boundaries: planner, simulation generation, optimization-config generation, and reporter can later change type while validators and execution contracts stay stable.

## Interfaces And Config

- Project default Python is 3.14, set by `.python-version` and `requires-python = ">=3.14,<3.15"`.
- Package and environment management use `uv`.
- Local LLM settings are documented in `.env.example`; copy it to `.env` for local runs.
- LiteLLM routing is provider-aware. For ARGO, use `AAD_PROVIDER=argo`, an ARGO model ID such as `claudesonnet45`, `AAD_API_KEY=$USER`, and `AAD_API_BASE=https://apps.inside.anl.gov/argoapi/v1`.
- Runtime dependencies: `academy-py`, `cheetah-accelerator`, `xopt`, `pydantic`, `pyyaml`, and `litellm`.
- Dev dependencies: `pytest`, `black`, and `isort`.
- CLI command: `aad run samples/fodo_twiss_beta.yaml --output runs/dev-smoke`.
- Core models:
  - `AgentConfig`
  - `DesignRequest`
  - `SimulationSpec`
  - `OptimizationSpec`
  - `RunSpec`
  - `ResultRecord`
- Sample request fields:
  - `agents.planner.type: static_fodo`
  - `agents.simulation.type: cheetah_static_fodo`
  - `agents.optimization_config.type: xopt_expected_improvement`
  - `agents.optimization_runner.type: xopt_local`
  - `agents.reporter.type: litellm`
- V1 validates the agent type values and fails clearly if an unimplemented switch such as `planner.type: llm` is requested.

## LLM Environment

Global project LLM variables:

- `AAD_MODEL`
- `AAD_PROVIDER`
- `AAD_API_KEY`
- `AAD_API_BASE`

Reporter-specific overrides:

- `AAD_REPORT_MODEL`, falling back to `AAD_MODEL`
- `AAD_REPORT_PROVIDER`, falling back to `AAD_PROVIDER`
- `AAD_REPORT_API_KEY`, falling back to `AAD_API_KEY`
- `AAD_REPORT_API_BASE`, falling back to `AAD_API_BASE`

If required reporter environment variables are missing, the workflow fails clearly. It must not silently fall back to deterministic reporting. API keys must never be committed, stored in YAML, or written to run artifacts.

The CLI loads `.env` automatically before running. Existing shell environment variables take precedence over values in `.env`.

## MVP Physics And Optimization

- Fixed FODO template with drift length, quadrupole length, and final drift length from YAML.
- Two optimized variables: focusing quadrupole strength `qf_k1` and defocusing quadrupole strength `qd_k1`.
- Bounds preserve focusing polarity: `qf_k1 >= 0` and `qd_k1 <= 0`.
- Incoming beam is defined by Twiss parameters and emittances.
- Objective minimizes normalized scalar loss between final `beta_x`/`beta_y` and target `beta_x`/`beta_y`.
- Xopt strategy is Expected Improvement with deterministic seed, random initialization budget, and bounded Bayesian optimization budget from YAML.
- V1 acceptance: pipeline completes, artifacts are complete, Cheetah evaluations are finite, and the report records status, initial loss, best loss, best parameters, and final beta values.

## Artifacts And Docs

Each run folder contains:

- `request.yaml`
- `validated_config.json`
- `lattice_metadata.json`
- `xopt_config.yaml`
- `vocs.yaml`
- `history.csv`
- `result.json`
- `report.md`

Documentation:

- This file is the canonical concrete MVP plan.
- `plan/Progress.md` tracks dated progress.
- `README.md` links to this plan while root conceptual docs remain background.

## Test Plan

- Unit-test YAML parsing and schema validation.
- Unit-test invalid variable bounds, polarity violations, and invalid beta targets.
- Unit-test agent-type validation so unimplemented config switches fail clearly.
- Unit-test Cheetah FODO construction and one finite simulation evaluation.
- Unit-test beta-loss calculation and Xopt config/VOCS generation.
- Unit-test `RunSpec` bundling for the local Academy execution path.
- Unit-test artifact writing.
- Unit-test workflow artifact creation with mocked Academy/LLM execution.
- Unit-test LLM reporting with an injected fake LiteLLM client; normal pytest must not make live LLM calls.
- Run `uv run pytest`, `uv run black --check .`, and `uv run isort --check-only .`.

## Implementation Status

Implemented:

- Python 3.14 project metadata, `.python-version`, and `uv.lock`.
- `.env.example` template and `.env` loading for CLI runs.
- Provider-aware LiteLLM model routing adapted from Osprey's ARGO path.
- V1 package under `src/agentic_accelerator_design`.
- Sample fixed-FODO request at `samples/fodo_twiss_beta.yaml`.
- CLI entrypoint `aad run`.
- Local Academy orchestration with exchange context binding.
- Five v1 Academy agents.
- Pydantic models for the planned interfaces.
- Cheetah fixed-FODO evaluator and serializable lattice metadata.
- Xopt Expected Improvement config generation and optimization runner.
- LiteLLM reporter with global-to-reporter env fallback.
- Run artifact writer for all planned files.
- Unit tests for validation, simulation, optimization config, reporting, artifact writing, and workflow artifact generation.

Not fully verified in this environment:

- Full `aad run samples/fodo_twiss_beta.yaml --output runs/dev-smoke` with live LLM reporting, because it requires real `AAD_MODEL`, `AAD_API_KEY`, and `AAD_API_BASE` values.

Clarified deviations from earlier draft:

- Python 3.14 is the accepted project default, replacing the earlier Python 3.12 wording.
- `plan/v1-demo.md` is the canonical plan file, replacing the earlier placeholder name `plan/ExecutionPlan.md`.
- The simulation agent returns metadata; the runtime Cheetah callable is reconstructed inside the optimization runner to keep Academy action payloads serializable.

## Assumptions And Sources

- Future LLM-generated simulation behavior must still pass schema and runtime validation before optimization.
- LiteLLM is configured with environment-provided model, API base, and API key for the third-party model endpoint.
- References checked during planning: [Academy Agent docs](https://docs.academy-agents.org/stable/api/agent/), [Academy Manager docs](https://docs.academy-agents.org/stable/api/manager/), [Cheetah docs](https://cheetah-accelerator.readthedocs.io/en/latest/accelerator.html), [Xopt Expected Improvement docs](https://xopt.xopt.org/api/generators/bayesian/expected_improvement/), and [LiteLLM docs](https://docs.litellm.ai/).

## Verification Commands

```bash
uv python install 3.14
uv sync --dev
uv run pytest
uv run black --check .
uv run isort --check-only .
```

If dependency resolution fails on Python 3.14, stop and report the incompatible package rather than downgrading Python silently.
