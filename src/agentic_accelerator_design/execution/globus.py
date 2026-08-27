"""Remote-execution backend that ships ``simulate()`` calls to a
Globus Compute endpoint.

Registered under ``name="globus"`` when ``globus-compute-sdk`` is
importable — otherwise the module is a no-op so environments without
the SDK stay working. Selected per-run via
``AAD_EXECUTION_BACKEND=globus`` (see ``plan/ExecutionBackend.md``);
targets the endpoint whose UUID lives in ``AAD_GLOBUS_ENDPOINT_ID``.

**Prereqs on the remote endpoint** (a Globus Compute endpoint you or
your admin has set up):

1. ``agentic_accelerator_design`` must be installed in the endpoint's
   Python environment — the shipped function imports the package's
   ``simulate_backends`` at runtime on the worker.
2. Whichever simulation backends the client wants to invoke remotely
   (Cheetah, Elegant) must have their runtime deps installed on the
   worker (``uv sync`` gets Cheetah; Elegant needs the APS binary on
   PATH plus ``soliday.sdds``).
3. The endpoint's amqp / result-queue must be reachable from the
   client — the SDK handles that on ``Executor.__init__``.

**Auth**: ``Executor()`` handles Globus authentication on first use
(opens a browser or reads a stored token). Headless deployments
should pre-run ``globus-compute-endpoint`` login flow to seed the
token cache. We don't touch auth code — the SDK owns it.

**Serialization**: Globus Compute serializes function args via
``ComputeSerializer`` (dill by default). Our ``BeamInput`` and
``LatticeDesign`` are pydantic models — pickle cleanly. The
``SimulationOutput`` return is a dataclass wrapping a Pydantic model —
also pickles. If we ever add a backend whose SimulationOutput carries
un-picklable handles (a live subprocess, an SDDS file handle), we'll
need a serialization strategy override.

**Timeout**: ``Executor.submit`` returns a ``concurrent.futures.Future``;
we block on ``future.result(timeout=self.task_timeout_seconds)`` so a
hung remote worker doesn't wedge the pipeline. Timeout is configurable
per backend instance (env-var ``AAD_GLOBUS_TASK_TIMEOUT_SECONDS``,
default 600).

**Deferred to a follow-up**:

* **Version handshake** — worker's package version can drift from the
  client. A `_remote_version_check()` first-submit call would catch
  this; not shipped in v1.
* **Endpoint health caching** — ``is_available()`` currently only checks
  config presence + SDK import. Pinging the endpoint's status endpoint
  and caching for 60 s would let callers fail fast on a downed
  endpoint without hitting the submit path.
* **Warm-restart / resume** — a run whose Globus task is running when
  the local pipeline crashes could re-attach to the task by ID rather
  than starting a new one. Requires persisting task IDs.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ..models import BeamInput, LatticeDesign
from ..simulation_backends.output import SimulationOutput
from . import register_backend

logger = logging.getLogger(__name__)

_ENDPOINT_ENV_VAR = "AAD_GLOBUS_ENDPOINT_ID"
_TIMEOUT_ENV_VAR = "AAD_GLOBUS_TASK_TIMEOUT_SECONDS"
_DEFAULT_TIMEOUT_SECONDS = 600.0


def _remote_simulate(
    backend_name: str,
    beam: BeamInput,
    lattice: LatticeDesign,
    *,
    seed: int,
    num_particles: int,
    matched: bool = False,
) -> SimulationOutput:
    """Function body shipped to the Globus Compute endpoint.

    Runs INSIDE the worker's Python process, NOT locally. Anything
    imported here must be importable on the worker — that's why we
    lazy-import ``get_backend`` here rather than at module load time
    (module load pulls in the whole execution package, which is fine
    on the client but redundant on the worker).

    Contract: same as the local backend's ``simulate()`` — return a
    :class:`SimulationOutput`, or raise the same exception a local
    call would raise (``MissingDependencyError`` when the worker
    doesn't have the backend's runtime deps installed;
    ``NotImplementedError`` on ``matched=True`` when the caller asked
    for Cheetah ring mode; a ``SimulationResult(status='failed', ...)``
    for tracking divergence).

    The exception propagates back to the caller's ``future.result()``
    with the traceback re-raised — Globus Compute's default serializer
    ships tracebacks alongside the exception type.
    """
    from ..simulation_backends import get_backend

    return get_backend(backend_name).simulate(
        beam,
        lattice,
        seed=seed,
        num_particles=num_particles,
        matched=matched,
    )


class GlobusComputeBackend:
    """Dispatch ``simulate()`` to a Globus Compute endpoint.

    Blocks in ``submit()`` until the remote future resolves (or times
    out). Reuses a single lazily-initialized ``Executor`` across calls
    so we don't re-authenticate per submit.
    """

    name = "globus"

    def __init__(
        self,
        endpoint_id: str | None = None,
        task_timeout_seconds: float | None = None,
    ) -> None:
        self._endpoint_id = endpoint_id or os.environ.get(_ENDPOINT_ENV_VAR)
        if task_timeout_seconds is None:
            raw = os.environ.get(_TIMEOUT_ENV_VAR, "")
            try:
                task_timeout_seconds = (
                    float(raw) if raw.strip() else _DEFAULT_TIMEOUT_SECONDS
                )
            except ValueError:
                logger.warning(
                    "%s=%r is not a float; using default %.1f s",
                    _TIMEOUT_ENV_VAR,
                    raw,
                    _DEFAULT_TIMEOUT_SECONDS,
                )
                task_timeout_seconds = _DEFAULT_TIMEOUT_SECONDS
        self._task_timeout_seconds: float = task_timeout_seconds
        self._executor: Any = None  # globus_compute_sdk.Executor when constructed

    @property
    def endpoint_id(self) -> str | None:
        return self._endpoint_id

    @property
    def task_timeout_seconds(self) -> float:
        return self._task_timeout_seconds

    def is_available(self) -> tuple[bool, str]:
        """(True, '') when this backend can accept a submission, else
        (False, human-readable reason). Cheap — checks config + SDK
        import only. Doesn't ping the endpoint (that's the deferred
        health-check work; a downed endpoint fails at submit time
        with a clear traceback either way)."""
        try:
            import globus_compute_sdk  # noqa: F401
        except ImportError as exc:
            return False, f"globus-compute-sdk not importable: {exc}"
        if not self._endpoint_id:
            return False, (
                f"{_ENDPOINT_ENV_VAR} is unset — set it to your Globus Compute "
                "endpoint UUID before selecting AAD_EXECUTION_BACKEND=globus."
            )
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
        """Ship the simulate() call to the endpoint, block until the
        result comes back or the timeout hits.

        First call constructs the ``Executor`` (which handles auth).
        Subsequent calls reuse it, so per-submit overhead is the
        function-serialization + task-queue latency, not auth.
        """
        available, reason = self.is_available()
        if not available:
            raise RuntimeError(f"GlobusComputeBackend not available: {reason}")

        if self._executor is None:
            from globus_compute_sdk import Executor

            self._executor = Executor(endpoint_id=self._endpoint_id)

        future = self._executor.submit(
            _remote_simulate,
            backend_name,
            beam,
            lattice,
            seed=seed,
            num_particles=num_particles,
            matched=matched,
        )
        return future.result(timeout=self._task_timeout_seconds)

    def shutdown(self) -> None:
        """Release the underlying Executor cleanly. Called by tests
        that install a stub Executor; production runs let the process
        exit take care of it."""
        if self._executor is not None:
            try:
                self._executor.shutdown()
            finally:
                self._executor = None


# Register unconditionally — the backend's is_available() reports
# missing-SDK / missing-endpoint reasons at check time. Registering
# under the name lets AAD_EXECUTION_BACKEND=globus resolve even
# before endpoint config is fully in place; a stale env var reads
# the same "not available" reason at first submit rather than
# surfacing as an "unknown backend" error at run-config load time.
try:
    register_backend(GlobusComputeBackend())
except Exception as exc:  # pragma: no cover - defensive
    logger.warning("GlobusComputeBackend registration failed on module import: %s", exc)
