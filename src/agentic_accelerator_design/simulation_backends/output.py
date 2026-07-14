"""Per-backend simulation output containers.

Every backend's ``simulate()`` returns a ``SimulationOutput`` subclass
carrying the flat ``SimulationResult`` (``.result``) plus whatever
backend-native handles the objective function might want to read
(Cheetah segment / beam objects, Elegant SDDS file paths, etc.).

Downstream code that only needs the flat schema reaches through
``simulate_design(...)`` (which unwraps ``.result`` at the boundary,
preserving today's contract). Code that wants the backend-native view
calls ``simulate_design_full(...)`` and ``isinstance``-narrows the
result. Subclasses stay deliberately empty today; fields are added when
a real consumer needs them, per the "don't overspecify" principle.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import SimulationResult


@dataclass
class SimulationOutput:
    """Base marker for a backend's simulation output.

    The ``result`` field is the flat, backend-agnostic view every
    downstream consumer (reporter, verification, artifact writer) reads
    today. Backend-specific handles live on subclasses.
    """

    result: SimulationResult


@dataclass
class CheetahOutput(SimulationOutput):
    """Cheetah backend output.

    Empty today; extended with segment / final beam handles when a
    consumer (objective function, verification) actually needs them.
    """


@dataclass
class ElegantOutput(SimulationOutput):
    """Elegant backend output.

    Empty today; extended with SDDS file paths and a run-dir handle
    when a consumer actually needs them.
    """
