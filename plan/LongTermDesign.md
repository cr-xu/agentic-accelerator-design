# Long-Term Design

## Project Goal

Build an agentic AI framework for accelerator lattice design. The system should translate user design intent into validated structured artifacts, run simulation and optimization workflows, and summarize results for iterative design.

## Core Workflow

### Optimization Only

1. User provides an optimization problem and a fixed lattice template.
2. The agent generates a VOCS configuration and selects a compatible optimizer.
3. The execution layer launches the job locally or through distributed resources.
4. The system retrieves results, produces a report, and iterates if needed.

### Full Iterative Design

1. User provides a natural-language design prompt.
2. The requirement parser converts the prompt into a structured design request.
3. The design planner proposes constrained lattice candidates from supported templates.
4. Deterministic validators check schemas, templates, physics sanity, simulation readiness, and optimization validity.
5. The optimization builder creates an Xopt-compatible VOCS configuration.
6. The execution backend runs the optimization through Academy.
7. Results are stored as structured records plus raw artifacts.
8. The result analyzer summarizes outcomes and recommends whether to continue iteration.

## Planned Components

| Component | Responsibility |
| --- | --- |
| Requirement Parser Agent | Convert user prompts into structured design requests. |
| Design Planner Agent | Select and parameterize supported lattice templates. |
| Optimization Config Agent | Produce optimization variables, objectives, constraints, and optimizer settings. |
| Execution Agent | Submit validated run specs to local, Globus Compute, or federated execution backends. |
| Result Analyzer Agent | Summarize best results, constraint satisfaction, artifacts, and next-step recommendations. |
| Schema Validator | Ensure all agent outputs match expected Python data models. |
| Template Validator | Reject unsupported lattice templates, element types, variables, and parameter ranges. |
| Physics Sanity Validator | Catch physically nonsensical configurations before simulation. |
| Simulation Validator | Run a small evaluation before launching a full optimization job. |
| Optimization Validator | Ensure objectives, constraints, bounds, and VOCS mappings are executable. |
| Result Validator | Confirm completed runs produce complete result records and artifacts. |

## Minimal Demo Direction

- Start with a fixed registry of supported lattice templates and observables.
- Keep LLM outputs restricted to structured configuration objects.
- Implement validation, simulation construction, optimization execution, and result storage deterministically in Python.
- Use Cheetah for initial simulation workflows and Xopt for optimization configuration and execution.
- Use Academy as the orchestration layer, beginning with local execution and extending later to Globus Compute or federated resources.

## Design Constraints

- Prefer schema-first interfaces for agent outputs.
- Avoid arbitrary code generation from agents.
- Keep public APIs stable unless explicitly approved for change.
- Add dependencies only after user approval.
- Use `uv` for environment setup and package management.
