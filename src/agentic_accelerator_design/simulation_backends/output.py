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

from dataclasses import dataclass, field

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
    num_particles_alive: int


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


@dataclass
class ElegantPerElement:
    """Widened per-element view Elegant writes to its twiss SDDS for free.

    Superset of :class:`~agentic_accelerator_design.models.TwissPoint`
    with the fields Elegant's ``&twiss_output`` block already emits but
    the flat TwissPoint drops — phase advances (ψ_x, ψ_y), dispersion
    derivatives (η'_x, η'_y), and the element name / type at each boundary.
    LLM-written objective functions read these to compute quantities the
    common TwissPoint projection can't express (per-element phase, chromatic
    footprint proxies, per-name lookups).

    Indexed the same as :attr:`SimulationResult.per_element`: entry ``[0]``
    is the initial state at s=0, entry ``[i+1]`` is the state after
    element i. ``name`` / ``kind`` come from Elegant's ``ElementName`` /
    ``ElementType`` columns; both fall back to an empty string when the
    SDDS row doesn't carry them (older Elegant, malformed files).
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


@dataclass
class ElegantOutput(SimulationOutput):
    """Elegant backend output.

    Carries the widened :class:`ElegantPerElement` per-element view
    alongside the flat :class:`SimulationResult`. ``per_element_full``
    defaults to an empty list only so hand-constructed instances in tests
    don't have to supply it.
    """

    per_element_full: list[ElegantPerElement] = field(default_factory=list)
