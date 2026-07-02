"""SimulationBackend protocol — the contract every simulator implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import BeamInput, LatticeDesign, SimulationResult


@runtime_checkable
class SimulationBackend(Protocol):
    """Contract every simulation backend must satisfy.

    Backends are singletons registered under a stable string name
    (e.g. "cheetah", "elegant") and reached through
    simulate_design(..., backend=...). Every backend returns
    SimulationResult in the schema defined by models.py, so downstream
    consumers (loss functions, chromaticity, reporting) never branch
    on which backend produced the result.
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
    ) -> SimulationResult:
        """Track the beam through the lattice; return per-element Twiss."""
        ...
