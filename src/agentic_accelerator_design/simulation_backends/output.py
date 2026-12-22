"""Per-backend simulation output containers.

Every backend's ``simulate()`` returns a ``SimulationOutput`` subclass
carrying the flat ``SimulationResult`` (``.result``) plus whatever
backend-native handles the objective function might want to read
(Cheetah per-element beam moments, Elegant SDDS file paths, etc.).

Downstream code that only needs the flat schema reaches through
``simulate_design(...)`` (which unwraps ``.result`` at the boundary,
preserving today's contract). Code that wants the backend-native view
calls ``simulate_design_full(...)`` and ``isinstance``-narrows the
result. New fields land on the subclasses when a real consumer needs
them, per the "don't overspecify" principle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..models import SimulationResult


@dataclass
class SimulationOutput:
    """Base marker for a backend's simulation output.

    The ``result`` field is the flat, backend-agnostic view every
    downstream consumer (reporter, verification, artifact writer) reads
    today. Backend-specific handles live on subclasses.
    """

    result: SimulationResult

    def exit_observables(self) -> dict[str, float]:
        """Finite scalar readings at the exit, in the backend's native units."""
        points = getattr(self, "per_element_full", [])
        readings = (
            vars(points[-1]).copy() if points else self.result.outgoing.model_dump()
        )
        scalars = getattr(self, "twiss_scalars", None)
        if scalars is not None:
            readings.update(vars(scalars))
        return {
            key: value
            for key, value in readings.items()
            if isinstance(value, (int, float)) and math.isfinite(value)
        }


@dataclass
class CheetahPerElement:
    """Widened per-element view Cheetah exposes for free at track time.

    Superset of :class:`~agentic_accelerator_design.models.TwissPoint`
    with the extras Cheetah's :class:`~cheetah.particles.ParticleBeam`
    computes at zero additional cost — bunch length, momentum spread,
    trajectory centroid position, normalized emittances, and the
    surviving-particle count. LLM-written objective functions read
    these to score things the common ``TwissPoint`` projection can't
    express (emittance growth, injection offset, transmission through
    apertures once those are wired).

    Indexed the same as :attr:`SimulationResult.per_element`: entry ``[0]``
    is the incoming beam BEFORE the first element, entry ``[i+1]`` is
    the beam AFTER ``lattice.elements[i]``. ``name`` and ``kind`` are
    ``None`` on entry ``[0]`` (there's no source element for the
    initial beam).
    """

    s_m: float
    name: str | None
    kind: str | None
    beta_x_m: float
    beta_y_m: float
    alpha_x: float
    alpha_y: float
    sigma_x_m: float
    sigma_y_m: float
    sigma_tau_m: float
    sigma_p: float
    mu_x_m: float
    mu_y_m: float
    dispersion_x_m: float
    dispersion_y_m: float
    emittance_x_normalized_m_rad: float
    emittance_y_normalized_m_rad: float
    energy_eV: float
    num_particles_alive: float
    # Linear screen response to entrance fractional momentum deviation, at fixed x and x'.
    r16_m: float | None = None


@dataclass
class CheetahOutput(SimulationOutput):
    """Cheetah backend output.

    Carries the widened :class:`CheetahPerElement` per-element view
    alongside the flat :class:`SimulationResult`. Both are populated on
    every ``simulate()`` call — ``per_element_full`` defaults to an
    empty list only so hand-constructed instances in tests don't have
    to supply it.
    """

    per_element_full: list[CheetahPerElement] = field(default_factory=list)
    outgoing_beam: Any = None


@dataclass
class ElegantPerElement:
    """Widened per-element view Elegant writes to its twiss SDDS for free.

    Superset of :class:`~agentic_accelerator_design.models.TwissPoint`
    with the fields Elegant's ``&twiss_output`` block already emits but
    the flat TwissPoint drops — phase advances (ψ_x, ψ_y), dispersion
    derivatives (η'_x, η'_y), the element name / type at each boundary,
    and the cumulative 6×6 linear transfer matrix from beamline origin
    to this element boundary (from ``&matrix_output``, ``None`` if that
    file failed to parse). LLM-written objective functions read these
    to compute quantities the common TwissPoint projection can't express
    (per-element phase, chromatic footprint proxies, per-name lookups,
    momentum resolution via |R_16|/σ_x, chicane R_56 for compression).

    Indexed the same as :attr:`SimulationResult.per_element`: entry ``[0]``
    is the initial state at s=0, entry ``[i+1]`` is the state after
    element i. ``name`` / ``kind`` come from Elegant's ``ElementName`` /
    ``ElementType`` columns; both fall back to an empty string when the
    SDDS row doesn't carry them (older Elegant, malformed files).

    ``matrix_R_cumulative`` is a 6×6 nested list (Elegant's convention:
    ``[[R11..R16], [R21..R26], ..., [R61..R66]]``) mapping the reference
    canonical variables ``(x, x', y, y', z, δp/p)`` from beamline origin
    to this s-position. ``None`` when the matrix SDDS was absent or
    malformed — objective functions should ``if entry.matrix_R_cumulative
    is None: return None`` to signal infeasible.
    """

    s_m: float
    name: str
    kind: str
    beta_x_m: float
    beta_y_m: float
    alpha_x: float
    alpha_y: float
    sigma_x_m: float
    sigma_y_m: float
    dispersion_x_m: float
    dispersion_y_m: float
    dispersion_x_prime: float
    dispersion_y_prime: float
    psi_x: float
    psi_y: float
    energy_eV: float
    matrix_R_cumulative: list[list[float]] | None = None


@dataclass
class ElegantTwissScalars:
    """Whole-line twiss scalars Elegant writes as SDDS parameters (not
    columns) on every ``&twiss_output`` — tunes, chromaticities, momentum
    compaction, equilibrium emittance, radiation damping times. Every field
    is ``None`` when Elegant didn't emit the corresponding parameter
    (transport-line runs with ``matched=0`` don't produce ring quantities,
    older Elegant releases omit some).

    LLM-written objective functions read these for ring-flavored objectives
    (match ν, correct ξ to zero, equilibrium-ε design targets, damping-time
    minimization for injection efficiency). For transport lines, most are
    ``None`` and objectives should guard accordingly.
    """

    nu_x: float | None = None
    nu_y: float | None = None
    chromaticity_x: float | None = None  # dnux/dp
    chromaticity_y: float | None = None  # dnuy/dp
    momentum_compaction: float | None = None  # alphac
    equilibrium_emittance_x: float | None = None  # ex0
    equilibrium_energy_spread: float | None = None  # Sdelta0
    energy_loss_per_turn_eV: float | None = None  # U0
    tau_x: float | None = None
    tau_y: float | None = None
    tau_delta: float | None = None
    damping_partition_x: float | None = None  # Jx
    damping_partition_y: float | None = None  # Jy
    damping_partition_delta: float | None = None  # JDelta
    p_central: float | None = None  # reference momentum (units: mc)


@dataclass
class ElegantOutput(SimulationOutput):
    """Elegant backend output.

    Carries the widened :class:`ElegantPerElement` per-element view AND the
    whole-line :class:`ElegantTwissScalars` alongside the flat
    :class:`SimulationResult`. Both default to empty / all-None so
    hand-constructed instances in tests don't have to supply them.
    """

    per_element_full: list[ElegantPerElement] = field(default_factory=list)
    twiss_scalars: ElegantTwissScalars = field(default_factory=ElegantTwissScalars)
