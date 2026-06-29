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

from .models import BeamInput, LatticeDesign, ParsedRequirements, TwissPoint
from .simulation import (
    DEFAULT_NUM_PARTICLES,
    REST_MASS_eV,
    _as_float,
    _build_cheetah_element,
    _safe_dispersion,
    simulate_design,
    total_energy_eV,
)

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


def _propagate_twiss(
    beam: BeamInput, lattice: LatticeDesign
) -> list[TwissPoint] | None:
    """Walk ``lattice`` with a centroid-only ParameterBeam and record Twiss at every interface.

    Returns N+1 points (entrance + after each of N elements). Returns
    ``None`` if Cheetah tracking raises or any β goes non-finite — caller
    treats either as ``well_defined=False``.

    Centroid-only (no particle sampling) → β and η are noise-free, so the
    line-integral chromaticity built on top is linear in k2 and additive
    across magnets. Default float32 dtype is preserved because Cheetah's
    Dipole map mixes Float/Double internally; the ~1e-6 rounding floor is
    still 3+ orders of magnitude below the old particle-tracking noise.
    """
    try:
        import cheetah
        import torch
    except ImportError:
        return None

    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rest = REST_MASS_eV[beam.particle]
    gamma = total_e / rest
    beta_rel = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma * gamma)))
    if beta_rel <= 0:
        return None
    eps_x = beam.emittance_x_normalized_m_rad / (beta_rel * gamma)
    eps_y = beam.emittance_y_normalized_m_rad / (beta_rel * gamma)

    incoming = cheetah.ParameterBeam.from_twiss(
        beta_x=torch.tensor(beam.twiss_x.beta_m),
        alpha_x=torch.tensor(beam.twiss_x.alpha),
        emittance_x=torch.tensor(eps_x),
        beta_y=torch.tensor(beam.twiss_y.beta_m),
        alpha_y=torch.tensor(beam.twiss_y.alpha),
        emittance_y=torch.tensor(eps_y),
        dispersion_x=torch.tensor(beam.twiss_x.dispersion_m),
        dispersion_y=torch.tensor(beam.twiss_y.dispersion_m),
        dispersion_px=torch.tensor(beam.twiss_x.dispersion_prime),
        dispersion_py=torch.tensor(beam.twiss_y.dispersion_prime),
        energy=torch.tensor(total_e),
        species=cheetah.Species(beam.particle),
    )

    points: list[TwissPoint] = [_param_twiss_point(incoming, 0.0)]
    current = incoming
    s = 0.0
    for el in lattice.elements:
        try:
            ch_el, _ = _build_cheetah_element(el, cheetah, torch, total_e, beam.particle)
            # Cheetah's Sextupole defaults to second-order tracking which only
            # supports ParticleBeam; force linear (drift-equivalent) for Twiss
            # propagation. The line-integral β·η·k2·L term captures the
            # chromatic contribution separately.
            if isinstance(ch_el, cheetah.Sextupole):
                ch_el.tracking_method = "linear"
            current = ch_el.track(current)
        except Exception:
            return None
        s += el.length_m
        pt = _param_twiss_point(current, s)
        if not (
            math.isfinite(pt.beta_x_m)
            and math.isfinite(pt.beta_y_m)
            and pt.beta_x_m > 0.0
            and pt.beta_y_m > 0.0
        ):
            return None
        points.append(pt)
    return points


def _param_twiss_point(beam, s: float) -> TwissPoint:
    # ParameterBeam exposes beta/alpha/dispersion analytically (no sampling).
    return TwissPoint(
        s_m=float(s),
        beta_x_m=_as_float(beam.beta_x),
        alpha_x=_as_float(beam.alpha_x),
        beta_y_m=_as_float(beam.beta_y),
        alpha_y=_as_float(beam.alpha_y),
        sigma_x_m=_as_float(beam.sigma_x),
        sigma_y_m=_as_float(beam.sigma_y),
        energy_eV=_as_float(beam.energy),
        dispersion_x_m=_safe_dispersion(beam, "dispersion_x"),
        dispersion_y_m=_safe_dispersion(beam, "dispersion_y"),
    )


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
