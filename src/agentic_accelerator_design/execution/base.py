"""ExecutionBackend Protocol — the contract every execution backend implements.

Two-axis taxonomy (see ``plan/ExecutionBackend.md``):
  * SimulationBackend — WHICH simulator (Cheetah vs Elegant)
  * ExecutionBackend — WHERE the simulator runs (local vs remote / HPC)

The pipeline threads both selectors independently: a run can be
``cheetah`` + ``local`` (default), ``elegant`` + ``local``, or a future
``elegant`` + ``globus`` (Elegant subprocess on a remote Globus Compute
endpoint). The seam lives at ``simulate_design_full``'s ``executor=``
kwarg — every simulation call gets routed through the executor's
``submit()`` method, which returns the same ``SimulationOutput`` shape
regardless of where the compute actually happened.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import BeamInput, LatticeDesign
from ..simulation_backends.output import SimulationOutput


@runtime_checkable
class ExecutionBackend(Protocol):
    """Contract every execution backend must satisfy.

    Backends are singletons registered under a stable string name
    (``"local"``, future ``"globus"``, etc.) and reached via
    :func:`agentic_accelerator_design.execution.get_execution_backend`.
    Selected per-run by ``RunConfig.execution_backend`` (env-var
    ``AAD_EXECUTION_BACKEND``).
    """

    name: str

    def is_available(self) -> tuple[bool, str]:
        """(True, "") when the backend can accept a submission right now,
        else (False, human-readable reason). LocalExecutionBackend always
        returns True; a future GlobusComputeBackend pings its endpoint
        here and caches for ~60s so a caller that asks is_available()
        before each submit() doesn't hammer the endpoint. Used at
        registration time and by callers who want to fail fast rather
        than have a submit() error a few seconds in.
        """
        ...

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
        """Dispatch a simulate() call. Blocks until the SimulationOutput
        comes back (already deserialized when the executor is remote).

        ``backend_name`` is the SimulationBackend selector ('cheetah' /
        'elegant') — the executor is responsible for resolving it to the
        actual backend (locally via ``get_backend``; remotely via a
        function-registry lookup on the endpoint).

        Contract: any exception the underlying simulate() would raise
        (MissingDependencyError, NotImplementedError for
        matched=True on Cheetah, etc.) must propagate as if the call
        had been inline. The remote implementation is responsible for
        catching exceptions on the worker and re-raising the same type
        at the caller.
        """
        ...
