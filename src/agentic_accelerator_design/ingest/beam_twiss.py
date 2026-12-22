"""Convert a Cheetah ``ParticleBeam`` into our ``BeamInput`` schema.

Uses Cheetah's own beam-property accessors (``beta_x``, ``alpha_x``,
``normalized_emittance_x``, ``energy``, ``species``, ``sigma_p``) so
the Twiss/emittance definitions match exactly what the Cheetah backend
would compute on the same beam.
"""

from __future__ import annotations

import math
from typing import Any

from ..models import BeamInput, TwissPlane
from ..simulation import REST_MASS_eV


class BeamStatisticsError(ValueError):
    """Raised when a beam's summary statistics can't produce a valid BeamInput."""


def cheetah_beam_to_beam_input(beam: Any) -> BeamInput:
    """Reduce a Cheetah ``ParticleBeam`` (or any object with the same
    property surface) into a ``BeamInput``.

    Requires these attributes on the input: ``beta_x``, ``alpha_x``,
    ``beta_y``, ``alpha_y``, ``normalized_emittance_x``,
    ``normalized_emittance_y``, ``energy`` (in eV, total),
    ``sigma_p`` (relative), and ``species`` (with a ``.name`` string).
    """
    energy_total_eV = _scalar(beam.energy)
    species_name = _extract_species_name(beam)
    rest = REST_MASS_eV.get(species_name)
    if rest is None:
        raise BeamStatisticsError(
            f"unsupported particle species {species_name!r}; "
            f"expected one of {sorted(REST_MASS_eV)}"
        )
    kinetic_eV = energy_total_eV - rest
    if kinetic_eV <= 0:
        raise BeamStatisticsError(
            f"beam total energy {energy_total_eV} eV is at or below "
            f"rest mass for {species_name}"
        )

    beta_x = _positive(beam.beta_x, "beta_x")
    beta_y = _positive(beam.beta_y, "beta_y")
    alpha_x = _finite(beam.alpha_x, "alpha_x")
    alpha_y = _finite(beam.alpha_y, "alpha_y")
    nemit_x = _positive(beam.normalized_emittance_x, "normalized_emittance_x")
    nemit_y = _positive(beam.normalized_emittance_y, "normalized_emittance_y")
    sigma_p = max(_scalar(beam.sigma_p), 0.0)

    return BeamInput(
        particle=species_name,
        energy_eV=kinetic_eV,
        energy_spread=sigma_p,
        bunch_length_m=(
            _finite(beam.sigma_tau, "sigma_tau") if hasattr(beam, "sigma_tau") else None
        ),
        bunch_charge_C=(
            _finite(beam.total_charge, "total_charge")
            if hasattr(beam, "total_charge")
            else None
        ),
        twiss_x=TwissPlane(beta_m=beta_x, alpha=alpha_x),
        twiss_y=TwissPlane(beta_m=beta_y, alpha=alpha_y),
        emittance_x_normalized_m_rad=nemit_x,
        emittance_y_normalized_m_rad=nemit_y,
    )


def _scalar(value: Any) -> float:
    """Coerce a torch scalar tensor / numpy scalar / plain number to float."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _positive(value: Any, name: str) -> float:
    v = _scalar(value)
    if not math.isfinite(v):
        raise BeamStatisticsError(f"{name} is non-finite ({v})")
    if v <= 0:
        raise BeamStatisticsError(f"{name} must be positive; got {v}")
    return v


def _finite(value: Any, name: str) -> float:
    v = _scalar(value)
    if not math.isfinite(v):
        raise BeamStatisticsError(f"{name} is non-finite ({v})")
    return v


def _extract_species_name(beam: Any) -> str:
    """Cheetah's species is a Species object with a `.name` attribute; be
    tolerant of the future ('electron' str) case too."""
    species = getattr(beam, "species", None)
    if species is None:
        raise BeamStatisticsError("beam has no `.species` attribute")
    name = getattr(species, "name", species)
    return str(name).lower()
