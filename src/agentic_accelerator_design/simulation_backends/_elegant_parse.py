"""Parse Elegant's twiss_output SDDS file into TwissPoint objects."""

from __future__ import annotations

import math
from pathlib import Path

from ..models import BeamInput, TwissPoint
from ..simulation import REST_MASS_eV, total_energy_eV

TWISS_COLUMNS: tuple[str, ...] = (
    "s",
    "betax",
    "alphax",
    "betay",
    "alphay",
    "etax",
    "etay",
)


class ElegantParseError(RuntimeError):
    """Raised when SDDS output is malformed, missing columns, or empty."""


def parse_twiss_sdds(twiss_path: Path, beam: BeamInput) -> list[TwissPoint]:
    """Read `elegant.twi` and return one TwissPoint per element boundary.

    The first row is the beam at s=0 (before the first element) and every
    subsequent row is the state after one element. That layout matches
    what CheetahBackend produces, so callers can treat both identically.
    """
    # Late import — the module must remain importable when soliday.sdds
    # isn't installed so is_available() can report the miss cleanly.
    try:
        import sdds
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise ElegantParseError(f"soliday.sdds not importable: {exc}") from exc

    if not twiss_path.exists():
        raise ElegantParseError(f"Elegant produced no twiss output at {twiss_path}")

    sdds_file = sdds.read(str(twiss_path))
    columns = sdds_file.values

    missing = [c for c in TWISS_COLUMNS if c not in columns]
    if missing:
        raise ElegantParseError(
            f"Elegant twiss output missing expected columns: {missing}"
        )
    if sdds_file.pages < 1:
        raise ElegantParseError(f"Elegant twiss output has no pages: {twiss_path}")

    # First (and only) page — twiss_output writes one page per run_control step
    # and we always request n_steps=1 implicitly by not adding &run_control.
    page = 0
    s_values = columns["s"][page]
    if len(s_values) == 0:
        raise ElegantParseError("Elegant twiss output has zero rows")

    eps_x_geom, eps_y_geom = _geometric_emittances(beam)
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    sigma_dp = max(float(beam.energy_spread), 0.0)

    points: list[TwissPoint] = []
    for i in range(len(s_values)):
        beta_x = float(columns["betax"][page][i])
        beta_y = float(columns["betay"][page][i])
        eta_x = float(columns["etax"][page][i])
        eta_y = float(columns["etay"][page][i])
        # sigma = sqrt(beta·eps_geometric + (eta·sigma_dp)^2). Matches the
        # standard textbook envelope formula, so per-plane sigmas stay
        # comparable to Cheetah's particle-sample sigmas.
        sigma_x = math.sqrt(max(0.0, beta_x * eps_x_geom + (eta_x * sigma_dp) ** 2))
        sigma_y = math.sqrt(max(0.0, beta_y * eps_y_geom + (eta_y * sigma_dp) ** 2))
        points.append(
            TwissPoint(
                s_m=float(s_values[i]),
                beta_x_m=beta_x,
                alpha_x=float(columns["alphax"][page][i]),
                beta_y_m=beta_y,
                alpha_y=float(columns["alphay"][page][i]),
                sigma_x_m=sigma_x,
                sigma_y_m=sigma_y,
                energy_eV=total_e,
                dispersion_x_m=eta_x,
                dispersion_y_m=eta_y,
            )
        )
    return points


def _geometric_emittances(beam: BeamInput) -> tuple[float, float]:
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rest = REST_MASS_eV[beam.particle]
    gamma = total_e / rest
    beta_rel = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma * gamma)))
    if beta_rel <= 0:
        raise ElegantParseError(
            f"Kinetic energy {beam.energy_eV} eV too low for {beam.particle}"
        )
    factor = beta_rel * gamma
    return (
        beam.emittance_x_normalized_m_rad / factor,
        beam.emittance_y_normalized_m_rad / factor,
    )
