# Agent Instructions

## Development Principles

- Develop project code in Python.
- Prefer small, direct changes that fit the existing structure.
- Do not introduce unnecessary abstractions. Add an abstraction only when it removes real duplication or clarifies behavior.
- Do not modify existing public APIs, interfaces, file formats, or user-visible behavior unless the user explicitly permits it.
- Do not make unrelated refactors while implementing a requested change.

## Dependencies and Environment

- Use `uv` for package installation, dependency updates, virtual environment setup, and lockfile management.
- Do not add new runtime or development dependencies without asking the user first.
- Prefer the standard library and existing project dependencies when they are sufficient.
- Do not switch package managers or introduce alternate environment tooling unless the user asks.

## Testing

- Write or update unit tests for code changes.
- Keep tests focused on the behavior being changed.
- Use the existing test framework when one exists. If no framework exists, prefer Python's standard `unittest` unless the user approves adding a dependency.
- Run the relevant unit tests before finishing when the project setup allows it.

## Formatting

- Format Python code with `black`.
- Sort Python imports with `isort`.
- Keep formatting-only changes separate from behavioral changes when practical.

## Code Quality

- Keep functions and modules easy to read before making them generic.
- Prefer explicit names and straightforward control flow.
- Validate inputs at the boundary of a feature or workflow.
- Preserve clear error messages and avoid swallowing exceptions without a reason.
