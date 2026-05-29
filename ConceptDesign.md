## Agents and Validation Layers for the Minimal Demo

The minimal demo follows a schema-first design: LLM agents propose structured design artifacts, while deterministic validation layers check whether the artifacts are syntactically valid, physically meaningful, and executable before any optimization job is launched.

### Agents

| Component                     | Role                                                                                                                                                                                                                                                           |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Requirement Parser Agent**  | Converts the user’s natural-language design request into a structured `DesignRequest` object. It extracts the task type, target observables, constraints, allowed lattice templates, and optimization intent.                                                  |
| **Design Planner Agent**      | Proposes one or more constrained lattice candidates from a predefined template registry, such as a FODO line, doublet, triplet, or compact matching section. It does not generate arbitrary executable code; it selects and parameterizes supported templates. |
| **Optimization Config Agent** | Converts the validated design candidate into an optimization configuration, including variables, bounds, objectives, constraints, and optimizer choice. Its output is mapped deterministically to an Xopt-compatible VOCS configuration.                       |
| **Execution Agent**           | Submits the validated `RunSpec` to the Academy execution backend. In the minimal demo, the same Academy interface should support local execution first, with later extension to Globus Compute or federated execution.                                         |
| **Result Analyzer Agent**     | Interprets the optimization result, summarizes the best solution, checks constraint satisfaction, and proposes whether another design iteration is warranted. It produces a short human-readable report and optionally recommends the next candidate to try.   |

### Validation Layers

| Component                    | Role                                                                                                                                                                                                                                                                                                |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Schema Validator**         | Checks that all agent outputs conform to the expected Pydantic schemas, such as `DesignRequest`, `LatticeCandidate`, `OptimizationConfig`, `RunSpec`, and `ResultRecord`. This is the first gate preventing malformed LLM outputs from entering the execution pipeline.                             |
| **Template Validator**       | Verifies that the proposed lattice uses only supported templates, element types, variables, and parameter ranges. For the minimal demo, this prevents the agent from inventing unsupported lattice structures or unsupported simulation features.                                                   |
| **Physics Sanity Validator** | Performs basic accelerator-physics checks before optimization, such as positive element lengths, finite beam parameters, reasonable quadrupole strength bounds, and physically meaningful initial beam moments. This layer catches configurations that are schema-valid but physically nonsensical. |
| **Simulation Validator**     | Instantiates the Cheetah simulation and runs a small test evaluation before launching the full optimization. It checks for runtime errors, NaNs, non-finite observables, missing diagnostics, and incompatible observable definitions.                                                              |
| **Optimization Validator**   | Ensures that the optimization problem is well defined: all variables have valid bounds, all objectives and constraints map to computable observables, and the selected optimizer is compatible with the problem type. It also verifies that the generated Xopt VOCS is valid.                       |
| **Execution Validator**      | Checks that the `RunSpec` contains the required execution metadata, including backend mode, resource settings, environment assumptions, and output locations. For the minimal demo, this primarily validates local Academy execution; remote endpoint validation can be added later.                |
| **Result Validator**         | Checks that the completed run produced a valid `ResultRecord`, including optimization history, best parameters, best objective values, constraint status, and output artifacts. This ensures that downstream analysis and reporting operate on complete and consistent results.                     |

### Minimal Demo Control Flow

1. The user provides a natural-language lattice design or optimization request.
2. The Requirement Parser Agent converts the prompt into a validated `DesignRequest`.
3. The Design Planner Agent selects and parameterizes one or more supported lattice templates.
4. The validation layers check schema correctness, template compatibility, physics sanity, simulation executability, and optimization validity.
5. The Execution Agent submits the validated `RunSpec` to the Academy backend.
6. The optimization runs using Cheetah as the simulation engine and Xopt as the optimizer.
7. The Result Validator checks the completed result.
8. The Result Analyzer Agent summarizes the outcome, stores the result, and optionally proposes the next design iteration.

### Minimal Implementation Recommendation

For the first demonstration, the system should support a fixed set of lattice templates and observables rather than arbitrary lattice generation. The LLM agents should only produce structured configuration objects, while deterministic code should handle validation, simulation construction, optimization execution, and result storage.
