"""Chromaticity metric via three-energy ParticleBeam tracking.

Two invariants worth preserving:

1. Tracking goes through ``Sextupole`` second-order. A linear transfer-matrix
   proxy would be blind to k2 — Cheetah's first-order Sextupole map is a
   drift — so the optimizer would converge to k2=0 against a metric that
   cannot see what sextupoles correct.

2. The three perturbed-energy tracks share ``seed`` and ``num_particles``
   (common random numbers), so ``Δβ`` isolates the chromatic signal instead
   of measuring sample noise three times.

Ring and transport modes compute the same slope numerically; the mode field
is preserved only so the reporter can describe it correctly.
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
    """Chromatic β-beat slope per plane; xi_* is None when well_defined is False."""

    xi_x: float | None
    xi_y: float | None
    mode: Literal["ring", "transport"]
    well_defined: bool


def _has_sextupole(lattice: LatticeDesign) -> bool:
    return any(el.kind == "sextupole" for el in lattice.elements)


def _resolve_mode(
    requirements: ParsedRequirements,
) -> Literal["ring", "transport"]:
    # ParsedRequirements may carry the "unknown" placeholder when built
    # outside parse_requirements; transport is the safer default.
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
    """Three-energy CRN tracking of the chromatic β-beat slope per plane."""
    # Auto-bump particle count with sextupoles: at δ=1e-3 the second-moment
    # sample noise on a single track otherwise swamps the chromatic signal.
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
