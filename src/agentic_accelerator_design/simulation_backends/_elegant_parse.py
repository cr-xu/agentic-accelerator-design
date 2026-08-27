"""Parse Elegant's twiss_output SDDS file into TwissPoint objects."""

from __future__ import annotations

import math
from pathlib import Path

from ..models import BeamInput, TwissPoint
from ..simulation import REST_MASS_eV, total_energy_eV
from .output import ElegantPerElement, ElegantTwissScalars

TWISS_COLUMNS: tuple[str, ...] = (
    "s",
    "betax",
    "alphax",
    "betay",
    "alphay",
    "etax",
    "etay",
)

# Optional twiss columns the widened parser reads when present. All missing →
# ElegantPerElement gets 0.0 / "" defaults so an older Elegant that only
# emits the required 7 columns still produces a valid (if sparse) full view.
_TWISS_OPTIONAL_COLUMNS: tuple[str, ...] = (
    "psix",
    "psiy",
    "etaxp",
    "etayp",
    "ElementName",
    "ElementType",
)

# Matrix SDDS columns Elegant's &matrix_output writes when order = 1 —
# every R element of the 6×6 transfer matrix from beamline origin to each
# element boundary. Row-major: R{i}{j} = cumulative_matrix[i-1][j-1].
_MATRIX_COLUMNS: tuple[str, ...] = tuple(
    f"R{i}{j}" for i in range(1, 7) for j in range(1, 7)
)


def parse_matrix_sdds(matrix_path: Path) -> list[list[list[float]]] | None:
    """Read an Elegant matrix SDDS and return one 6×6 nested list per row,
    representing the cumulative linear transfer matrix from beamline origin
    to that s-position. Returns ``None`` when the file is missing, empty,
    or lacks the required ``R11..R66`` columns — the caller degrades every
    ``matrix_R_cumulative`` to ``None`` in that case rather than raising.
    """
    if not matrix_path.exists():
        return None
    try:
        import sdds
    except ImportError:  # pragma: no cover - depends on uv sync.
        return None
    try:
        sdds_file = sdds.read(str(matrix_path))
    except Exception:
        return None
    columns = sdds_file.values
    for name in _MATRIX_COLUMNS:
        if name not in columns:
            return None
    if sdds_file.pages < 1:
        return None
    page = 0
    n_rows = len(columns["R11"][page])
    if n_rows == 0:
        return None
    matrices: list[list[list[float]]] = []
    for row in range(n_rows):
        m = [[0.0] * 6 for _ in range(6)]
        for i in range(1, 7):
            for j in range(1, 7):
                m[i - 1][j - 1] = float(columns[f"R{i}{j}"][page][row])
        matrices.append(m)
    return matrices


class ElegantParseError(RuntimeError):
    """Raised when SDDS output is malformed, missing columns, or empty."""


def parse_twiss_sdds(twiss_path: Path, beam: BeamInput) -> list[TwissPoint]:
    """Read `elegant.twi` and return one TwissPoint per element boundary.

    The first row is the beam at s=0 (before the first element) and every
    subsequent row is the state after one element. That layout matches
    what CheetahBackend produces, so callers can treat both identically.
    """
    points, _, _ = _parse_twiss_sdds_full(twiss_path, beam)
    return points


def parse_twiss_sdds_widened(
    twiss_path: Path,
    beam: BeamInput,
    matrix_path: Path | None = None,
) -> tuple[list[TwissPoint], list[ElegantPerElement], ElegantTwissScalars]:
    """Return the flat TwissPoints, the widened ElegantPerElement list,
    AND the whole-line ElegantTwissScalars (tunes / chromaticities /
    damping) from a single pass over the SDDS files. ElegantBackend uses
    this to populate ``ElegantOutput.{result.per_element, per_element_full,
    twiss_scalars}`` in one shot.

    ``matrix_path`` is the ``&matrix_output`` SDDS. When it's missing or
    malformed, every ``ElegantPerElement.matrix_R_cumulative`` stays
    ``None`` — the twiss halves of the widened view still populate cleanly.
    """
    return _parse_twiss_sdds_full(twiss_path, beam, matrix_path)


def _parse_twiss_sdds_full(
    twiss_path: Path,
    beam: BeamInput,
    matrix_path: Path | None = None,
) -> tuple[list[TwissPoint], list[ElegantPerElement], ElegantTwissScalars]:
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

    # Optional column lookups — degrade to sensible defaults when the SDDS
    # doesn't carry them so older Elegant releases still parse cleanly.
    def _opt_col(name: str) -> object:
        return columns[name][page] if name in columns else None

    psix = _opt_col("psix")
    psiy = _opt_col("psiy")
    etaxp = _opt_col("etaxp")
    etayp = _opt_col("etayp")
    element_names = _opt_col("ElementName")
    element_types = _opt_col("ElementType")

    # Load cumulative transfer matrices once — a missing/malformed matrix
    # file just means every ElegantPerElement.matrix_R_cumulative stays None.
    matrices = parse_matrix_sdds(matrix_path) if matrix_path is not None else None

    points: list[TwissPoint] = []
    full_points: list[ElegantPerElement] = []
    for i in range(len(s_values)):
        beta_x = float(columns["betax"][page][i])
        beta_y = float(columns["betay"][page][i])
        eta_x = float(columns["etax"][page][i])
        eta_y = float(columns["etay"][page][i])
        alpha_x = float(columns["alphax"][page][i])
        alpha_y = float(columns["alphay"][page][i])
        # sigma = sqrt(beta·eps_geometric + (eta·sigma_dp)^2). Matches the
        # standard textbook envelope formula, so per-plane sigmas stay
        # comparable to Cheetah's particle-sample sigmas.
        sigma_x = math.sqrt(max(0.0, beta_x * eps_x_geom + (eta_x * sigma_dp) ** 2))
        sigma_y = math.sqrt(max(0.0, beta_y * eps_y_geom + (eta_y * sigma_dp) ** 2))
        s_m = float(s_values[i])
        points.append(
            TwissPoint(
                s_m=s_m,
                beta_x_m=beta_x,
                alpha_x=alpha_x,
                beta_y_m=beta_y,
                alpha_y=alpha_y,
                sigma_x_m=sigma_x,
                sigma_y_m=sigma_y,
                energy_eV=total_e,
                dispersion_x_m=eta_x,
                dispersion_y_m=eta_y,
            )
        )
        full_points.append(
            ElegantPerElement(
                s_m=s_m,
                name=str(element_names[i]) if element_names is not None else "",
                kind=str(element_types[i]) if element_types is not None else "",
                beta_x_m=beta_x,
                beta_y_m=beta_y,
                alpha_x=alpha_x,
                alpha_y=alpha_y,
                sigma_x_m=sigma_x,
                sigma_y_m=sigma_y,
                dispersion_x_m=eta_x,
                dispersion_y_m=eta_y,
                dispersion_x_prime=float(etaxp[i]) if etaxp is not None else 0.0,
                dispersion_y_prime=float(etayp[i]) if etayp is not None else 0.0,
                psi_x=float(psix[i]) if psix is not None else 0.0,
                psi_y=float(psiy[i]) if psiy is not None else 0.0,
                energy_eV=total_e,
                matrix_R_cumulative=(
                    matrices[i] if matrices and i < len(matrices) else None
                ),
            )
        )
    scalars = _extract_twiss_scalars(sdds_file, page)
    return points, full_points, scalars


# Elegant twiss SDDS parameter names → ElegantTwissScalars field. All
# optional — a transport-line run (matched=0) omits ring quantities, and
# older Elegant releases skip damping partitions.
_TWISS_PARAMETER_MAP: dict[str, str] = {
    "nux": "nu_x",
    "nuy": "nu_y",
    "dnux/dp": "chromaticity_x",
    "dnuy/dp": "chromaticity_y",
    "alphac": "momentum_compaction",
    "ex0": "equilibrium_emittance_x",
    "Sdelta0": "equilibrium_energy_spread",
    "U0": "energy_loss_per_turn_eV",
    "taux": "tau_x",
    "tauy": "tau_y",
    "taudelta": "tau_delta",
    "Jx": "damping_partition_x",
    "Jy": "damping_partition_y",
    "Jdelta": "damping_partition_delta",
    "pCentral": "p_central",
}


def _extract_twiss_scalars(sdds_file, page: int) -> ElegantTwissScalars:
    """Pull whole-line twiss parameters off the twiss SDDS.

    sdds.soliday stores both columns AND parameters in ``sdds_file.values``,
    distinguished by the entry shape at ``values[name][page]``: columns are
    lists (one entry per row), parameters are scalars. The optional
    ``definitions`` dict maps each name to a ``Parameter`` / ``Column``
    marker — we use it to skip columns cleanly. Every scalar stays ``None``
    when the SDDS didn't emit it (transport lines omit ring quantities,
    older Elegant skips damping partitions).
    """
    values = getattr(sdds_file, "values", None)
    if not isinstance(values, dict):
        return ElegantTwissScalars()
    definitions = getattr(sdds_file, "definitions", None) or {}

    kwargs: dict[str, float] = {}
    for sdds_name, field_name in _TWISS_PARAMETER_MAP.items():
        raw = values.get(sdds_name)
        if raw is None:
            continue
        # Skip columns that happen to collide with a parameter name.
        def_type = type(definitions.get(sdds_name)).__name__
        if def_type == "Column":
            continue
        try:
            scalar = raw[page]
        except IndexError, TypeError:
            continue
        try:
            kwargs[field_name] = float(scalar)
        except TypeError, ValueError:
            continue
    return ElegantTwissScalars(**kwargs)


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
