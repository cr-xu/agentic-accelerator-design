"""Chromaticity metric via three-energy ParticleBeam tracking.

Two design notes that matter:

1. We track second-order through ``Sextupole`` (Cheetah's default since the
   previous commit). The earlier "extract tune from a linear transfer matrix
   at three momenta" idea would be blind to sextupole k2 — Cheetah's first-
   order Sextupole map is a drift, so the optimizer would converge to k2=0
   against a metric that cannot see what sextupoles correct.

2. The three perturbed-energy tracks share the same ``seed`` and
   ``num_particles``. That gives common random numbers across the three
   ensembles — the same Gaussian draws, only the energy differs — so
   ``Δβ`` between them isolates the chromatic signal instead of measuring
   sample noise three times.

Both ``ring`` and ``transport`` modes compute the same chromatic β-beat
slope ``(β(+δ) − β(−δ)) / (2·β(0)·δ)``. The mode field is preserved on the
return value so the reporter and UI can describe it correctly to the user
(tune-chromaticity proxy for a periodic cell vs literal exit β-beat for a
transport line), but the numerics are identical — sextupoles in dispersion
reduce the same quantity in both interpretations.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from .models import LatticeDesign, ParsedRequirements
from .simulation import DEFAULT_NUM_PARTICLES, simulate_design

DEFAULT_DELTA = 1.0e-3
SEXTUPOLE_NUM_PARTICLES = 5000


class Chromaticity(BaseModel):
    """Chromatic β-beat slope, one number per plane.

    ``xi_x`` and ``xi_y`` are ``None`` when ``well_defined`` is False — that
    happens whenever one of the three perturbed simulations diverged or
    returned non-finite β. The loss path treats those as +inf (the lattice
    isn't viable at the requested momentum range).
    """

    xi_x: float | None
    xi_y: float | None
    mode: Literal["ring", "transport"]
    well_defined: bool


def _has_sextupole(lattice: LatticeDesign) -> bool:
    return any(el.kind == "sextupole" for el in lattice.elements)


def _resolve_mode(
    requirements: ParsedRequirements,
) -> Literal["ring", "transport"]:
    """``ParsedRequirements`` may still carry the "unknown" placeholder if the
    caller constructed it without going through ``parse_requirements`` (e.g.
    in tests). Fall back to transport, which is the safer default."""
    topology = requirements.lattice_topology
    if topology == "ring":
        return "ring"
    return "transport"


def compute_chromaticity(
    requirements: ParsedRequirements,
    lattice: LatticeDesign,
    seed: int = 0,
    delta: float = DEFAULT_DELTA,
    num_particles: int | None = None,
) -> Chromaticity:
    """Three-energy CRN tracking. Returns the chromatic β-beat slope per plane.

    When ``num_particles`` is left at None it auto-bumps to 5000 in the
    presence of sextupoles, where second-moment sample noise on a single
    track can otherwise swamp the chromatic signal at δ = 1e-3.
    """
    mode = _resolve_mode(requirements)
    if num_particles is None:
        num_particles = (
            SEXTUPOLE_NUM_PARTICLES
            if _has_sextupole(lattice)
            else DEFAULT_NUM_PARTICLES
        )

    beam = requirements.beam
    base_energy = beam.energy_eV

    def track_at(scale: float):
        perturbed = beam.model_copy(update={"energy_eV": base_energy * scale})
        return simulate_design(
            perturbed, lattice, seed=seed, num_particles=num_particles
        )

    r_minus = track_at(1.0 - delta)
    r_zero = track_at(1.0)
    r_plus = track_at(1.0 + delta)

    if any(r.status != "ok" for r in (r_minus, r_zero, r_plus)):
        return Chromaticity(xi_x=None, xi_y=None, mode=mode, well_defined=False)

    bx0 = r_zero.outgoing.beta_x_m
    by0 = r_zero.outgoing.beta_y_m
    bxp, bxm = r_plus.outgoing.beta_x_m, r_minus.outgoing.beta_x_m
    byp, bym = r_plus.outgoing.beta_y_m, r_minus.outgoing.beta_y_m

    values = (bx0, by0, bxp, bxm, byp, bym)
    if not all(math.isfinite(v) and v > 0.0 for v in values):
        return Chromaticity(xi_x=None, xi_y=None, mode=mode, well_defined=False)

    xi_x = (bxp - bxm) / (2.0 * bx0 * delta)
    xi_y = (byp - bym) / (2.0 * by0 * delta)
    return Chromaticity(xi_x=xi_x, xi_y=xi_y, mode=mode, well_defined=True)
