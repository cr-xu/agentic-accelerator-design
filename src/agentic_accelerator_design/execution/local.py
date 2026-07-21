"""In-process execution backend — the default. Zero indirection cost.

Every ``submit()`` is a one-line delegate to the same
``get_backend(name).simulate(...)`` the pipeline used before the
executor seam existed, so switching a run's execution backend from
"local" to something else changes nothing observable when the something
else is another local implementation.
"""

from __future__ import annotations

from ..models import BeamInput, LatticeDesign
from ..simulation_backends import get_backend
from ..simulation_backends.output import SimulationOutput
from . import register_backend


class LocalExecutionBackend:
    """Run simulate() inline. Default for every run unless
    ``RunConfig.execution_backend`` says otherwise."""

    name = "local"

    def is_available(self) -> tuple[bool, str]:
        # Local always available — the SIMULATION backend availability
        # (cheetah/elegant importable) is checked separately at submit
        # time via get_backend(name).is_available(), so a caller that
        # wants to fail fast on missing sim deps asks the simulation
        # backend, not the executor.
        return True, ""

    def submit(
        self,
        backend_name: str,
        beam: BeamInput,
        lattice: LatticeDesign,
        *,
        seed: int,
        num_particles: int,
        matched: bool = False,
    ) -> SimulationOutput:
        return get_backend(backend_name).simulate(
            beam,
            lattice,
            seed=seed,
            num_particles=num_particles,
            matched=matched,
        )


register_backend(LocalExecutionBackend())
