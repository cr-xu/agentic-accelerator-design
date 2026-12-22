"""Registry of simulation backends.

Each backend module (cheetah.py, elegant.py, ...) is responsible for
calling register_backend() at import time when its runtime prerequisites
are met. Consumers reach backends via get_backend(name).
"""

from __future__ import annotations

from .base import SimulationBackend

_BACKENDS: dict[str, SimulationBackend] = {}


def register_backend(backend: SimulationBackend) -> None:
    """Register a backend under its `name`. Re-registration overrides."""
    _BACKENDS[backend.name] = backend


def unregister_backend(name: str) -> None:
    """Remove a backend from the registry. Silent no-op if absent."""
    _BACKENDS.pop(name, None)


def get_backend(name: str) -> SimulationBackend:
    """Return the registered backend for `name`, else raise ValueError."""
    try:
        return _BACKENDS[name]
    except KeyError:
        available = sorted(_BACKENDS)
        raise ValueError(
            f"Unknown simulation backend: {name!r}. Available: {available}"
        ) from None


def list_backends() -> list[str]:
    """Return the sorted list of registered backend names."""
    return sorted(_BACKENDS)


__all__ = [
    "SimulationBackend",
    "get_backend",
    "list_backends",
    "register_backend",
    "unregister_backend",
]

# Auto-register built-in backends for their side effect (register_backend
# call at module bottom). Each backend module is import-safe even when its
# runtime deps are missing; is_available() surfaces that at call time.
from . import cheetah as _cheetah  # noqa: E402,F401
from . import elegant as _elegant  # noqa: E402,F401
