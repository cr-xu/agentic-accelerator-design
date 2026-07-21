"""Execution backends — where simulate() calls actually run (local vs remote).

Distinct from :mod:`agentic_accelerator_design.simulation_backends` (which
picks WHICH SIMULATOR — Cheetah vs Elegant). See ``plan/ExecutionBackend.md``
for the two-axis taxonomy.

Backends self-register at import time (same pattern as SimulationBackend).
Only the LocalExecutionBackend registers unconditionally; a future
GlobusExecutionBackend guards on ``import globus_compute_sdk`` availability
so absence of the SDK doesn't break the local path.
"""

from __future__ import annotations

from .base import ExecutionBackend

_BACKENDS: dict[str, ExecutionBackend] = {}


def register_backend(backend: ExecutionBackend) -> None:
    """Register an ExecutionBackend under its ``name``. Called at
    module-import time by each backend module."""
    _BACKENDS[backend.name] = backend


def unregister_backend(name: str) -> None:
    """Remove a registered backend (used by tests that install stubs)."""
    _BACKENDS.pop(name, None)


def get_execution_backend(name: str) -> ExecutionBackend:
    """Return the registered ExecutionBackend by name. Raises KeyError
    with a helpful message listing the registered names when the caller's
    name isn't known (which is a config bug, not a runtime failure)."""
    try:
        return _BACKENDS[name]
    except KeyError as exc:
        raise KeyError(
            f"No ExecutionBackend registered under {name!r}. Registered: "
            f"{sorted(_BACKENDS)}. Set AAD_EXECUTION_BACKEND to one of those "
            f"or leave it unset for the 'local' default."
        ) from exc


def registered_execution_backend_names() -> list[str]:
    """List currently-registered execution backends. Used by the run-config
    validator to warn on unknown names at load time rather than at first
    simulate call."""
    return sorted(_BACKENDS)


__all__ = [
    "ExecutionBackend",
    "get_execution_backend",
    "register_backend",
    "registered_execution_backend_names",
    "unregister_backend",
]

# Auto-register built-in backends for their side effect (register_backend
# call at module import). Import order: local first so it's the default
# when config resolution can't find a requested name.
from . import local  # noqa: E402, F401

# Globus Compute backend is soft-imported — a machine without
# globus-compute-sdk (e.g., a headless test environment) skips it
# rather than failing package import. When the SDK IS present, the
# backend self-registers under name="globus" and its is_available()
# reports remaining prerequisites (endpoint UUID env var) at check
# time.
try:
    from . import globus  # noqa: E402, F401
except ImportError:  # pragma: no cover - depends on optional dep install
    pass
