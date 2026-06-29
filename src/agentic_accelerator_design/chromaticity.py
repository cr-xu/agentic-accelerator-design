"""Chromaticity metric via analytical line-integral over propagated Twiss.

  ξ_x = -1/(4π) · Σ β_x·k1·L (quads)  +  1/(4π) · Σ β_x·η_x·k2·L (sextupoles)
  ξ_y = +1/(4π) · Σ β_y·k1·L (quads)  -  1/(4π) · Σ β_y·η_x·k2·L (sextupoles)

β and η come from a single noise-free ParameterBeam Twiss propagation at the
design energy. Linear in k2 (sextupole sign matters), additive across
magnets, and exactly zero for non-dispersive sextupoles — properties the
previous 5000-particle second-moment metric could not deliver.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel

from .models import BeamInput, LatticeDesign, ParsedRequirements, TwissPoint
from .simulation import (
    REST_MASS_eV,
    _as_float,
    _build_cheetah_element,
    _safe_dispersion,
    gradient_to_k1,
    sextupole_gradient_to_k2,
    total_energy_eV,
)

DEFAULT_DELTA = 1.0e-3
SEXTUPOLE_NUM_PARTICLES = 5000
_INV_FOUR_PI = 1.0 / (4.0 * math.pi)


class Chromaticity(BaseModel):
    """Chromatic β-beat slope per plane; xi_* is None when well_defined is False."""

    xi_x: float | None
    xi_y: float | None
    mode: Literal["ring", "transport"]
    well_defined: bool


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
    """Analytical line-integral chromaticity per plane.

    ``seed``, ``delta``, and ``num_particles`` are kept for back-compat but
    no longer affect the result — the formula uses one noise-free Twiss
    propagation, not three perturbed-energy particle tracks.
    """
    del seed, delta, num_particles  # signature-only; no longer used
    mode = _resolve_mode(requirements)
    beam = requirements.beam

    points = _propagate_twiss(beam, lattice)
    if points is None:
        return Chromaticity(xi_x=None, xi_y=None, mode=mode, well_defined=False)

    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    xi_x = 0.0
    xi_y = 0.0
    for el, pt_in, pt_out in zip(lattice.elements, points[:-1], points[1:]):
        beta_x = 0.5 * (pt_in.beta_x_m + pt_out.beta_x_m)
        beta_y = 0.5 * (pt_in.beta_y_m + pt_out.beta_y_m)
        eta_x = 0.5 * (pt_in.dispersion_x_m + pt_out.dispersion_x_m)
        if el.kind == "quadrupole":
            k1 = (
                el.k1_1_per_m2
                if el.k1_1_per_m2 is not None
                else gradient_to_k1(el.gradient_T_per_m, total_e, beam.particle)
            )
            xi_x -= _INV_FOUR_PI * beta_x * k1 * el.length_m
            xi_y += _INV_FOUR_PI * beta_y * k1 * el.length_m
        elif el.kind == "sextupole":
            k2 = (
                el.k2_1_per_m3
                if el.k2_1_per_m3 is not None
                else sextupole_gradient_to_k2(
                    el.gradient2_T_per_m2, total_e, beam.particle
                )
            )
            xi_x += _INV_FOUR_PI * beta_x * eta_x * k2 * el.length_m
            xi_y -= _INV_FOUR_PI * beta_y * eta_x * k2 * el.length_m
        elif el.kind == "dipole" and el.length_m > 0.0:
            # Sector-bend contributes natural x-plane chromaticity via
            # 1/ρ² = (θ/L)² effective focusing; no y-plane term at this order.
            angle = (
                el.bend_angle_rad
                if el.bend_angle_rad is not None
                else 0.0
            )
            if angle != 0.0:
                xi_x -= _INV_FOUR_PI * beta_x * (angle * angle) / el.length_m

    if not (math.isfinite(xi_x) and math.isfinite(xi_y)):
        return Chromaticity(xi_x=None, xi_y=None, mode=mode, well_defined=False)
    return Chromaticity(xi_x=xi_x, xi_y=xi_y, mode=mode, well_defined=True)
