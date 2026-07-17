"""SimulationBackend protocol — the contract every simulator implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import BeamInput, LatticeDesign
from .output import SimulationOutput


@runtime_checkable
class SimulationBackend(Protocol):
    """Contract every simulation backend must satisfy.

    Backends are singletons registered under a stable string name
    (e.g. "cheetah", "elegant") and reached through
    simulate_design(..., backend=...). Every backend returns a
    SimulationOutput subclass carrying the flat SimulationResult plus
    any backend-native handles (segments, SDDS file paths, ...) an
    objective function might want to read. Callers that only need the
    flat schema use simulate_design(...) which unwraps .result; callers
    that want the backend view use simulate_design_full(...) and
    isinstance-narrow.
    """

    name: str

    def is_available(self) -> tuple[bool, str]:
        """(True, "") when ready to run, else (False, human-readable reason).

        Used at registration time and by callers who want to fail fast
        with a diagnostic instead of hitting a subprocess/import error
        inside simulate().
        """
        ...

    def supported_kinds(self) -> set[str]:
        """Element `kind` values this backend can simulate.

        A future "auto-select" router can compare a lattice's kinds
        against this set; for now it also documents backend coverage.
        """
        ...

    def simulate(
        self,
        beam: BeamInput,
        lattice: LatticeDesign,
        *,
        seed: int,
        num_particles: int,
        matched: bool = False,
    ) -> SimulationOutput:
        """Track the beam through the lattice; return a per-backend
        SimulationOutput wrapping the per-element Twiss.

        ``matched=True`` requests ring / periodic-solution mode (closed-orbit
        + matched-Twiss solver). Backends that don't support periodic runs
        must raise ``NotImplementedError`` — see ``plan/BackendChoice.md``
        for the routing policy. Elegant supports both matched=False
        (transport, default) and matched=True; Cheetah is transport-only.
        """
        ...
