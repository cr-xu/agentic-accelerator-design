"""Elegant subprocess simulation backend."""

from __future__ import annotations

import tempfile
from pathlib import Path

from ..models import BeamInput, LatticeDesign, SimulationResult
from . import register_backend
from ._elegant_lattice import FULLY_MAPPED_KINDS, write_lte
from ._elegant_parse import ElegantParseError, parse_twiss_sdds_widened
from ._elegant_run import (
    ElegantMissingError,
    build_ele_body,
    elegant_binary_available,
    run_elegant_subprocess,
)
from .output import ElegantOutput

_LTE_FILENAME = "lattice.lte"
_ELE_FILENAME = "run.ele"
_TWISS_FILENAME = "elegant.twi"
_MATRIX_FILENAME = "elegant.mat"


class ElegantBackend:
    """Runs the APS Elegant binary in a temp dir and parses SDDS output."""

    name = "elegant"

    def is_available(self) -> tuple[bool, str]:
        ok, msg = elegant_binary_available()
        if not ok:
            return False, msg
        try:
            import sdds  # noqa: F401
        except ImportError as exc:
            return False, f"soliday.sdds not importable: {exc}"
        return True, ""

    def supported_kinds(self) -> set[str]:
        return set(FULLY_MAPPED_KINDS)

    def simulate(
        self,
        beam: BeamInput,
        lattice: LatticeDesign,
        *,
        seed: int = 0,  # accepted for interface parity; twiss_output is deterministic
        num_particles: int = 0,  # accepted for interface parity; not used here
        matched: bool = False,
    ) -> ElegantOutput:
        """Run Elegant on ``lattice``. ``matched=True`` switches Elegant into
        ring/periodic mode (closed-orbit + matched-Twiss solver); the caller
        is responsible for supplying a lattice that actually closes (LINE
        that returns to the start). See ``build_ele_body`` for the
        matched-vs-transport LTE differences.
        """
        if beam._particle_beam is not None:
            raise NotImplementedError(
                "Elegant optics mode accepts beam moments; particle tracking is unavailable"
            )
        available, reason = self.is_available()
        if not available:
            raise ElegantMissingError(reason)

        # NB: keeping the temp dir alive across the whole call so intermediate
        # SDDS files stay readable; TemporaryDirectory removes it on __exit__.
        with tempfile.TemporaryDirectory(prefix="elegant_run_") as tmp:
            run_dir = Path(tmp)
            lte_body, lte_warnings = write_lte(beam, lattice)
            (run_dir / _LTE_FILENAME).write_text(lte_body)
            (run_dir / _ELE_FILENAME).write_text(
                build_ele_body(
                    lattice_filename=_LTE_FILENAME,
                    twiss_output_filename=_TWISS_FILENAME,
                    matrix_output_filename=_MATRIX_FILENAME,
                    beam=beam,
                    matched=matched,
                )
            )

            try:
                run = run_elegant_subprocess(
                    run_dir=run_dir, ele_filename=_ELE_FILENAME
                )
            except Exception as exc:
                return _empty_failed(
                    beam,
                    warnings=lte_warnings,
                    error=f"elegant subprocess raised: {exc}",
                )

            if run.exit_code != 0:
                return _empty_failed(
                    beam,
                    warnings=lte_warnings,
                    error=(
                        f"elegant exited {run.exit_code}. "
                        f"stderr tail: {run.stderr[-500:].strip() or '(empty)'}"
                    ),
                )

            try:
                points, full_points, twiss_scalars = parse_twiss_sdds_widened(
                    run.twiss_output_path,
                    beam,
                    matrix_path=run.matrix_output_path,
                )
            except ElegantParseError as exc:
                return _empty_failed(
                    beam, warnings=lte_warnings, error=f"SDDS parse failed: {exc}"
                )

        if not points:
            return _empty_failed(
                beam, warnings=lte_warnings, error="elegant produced zero twiss rows"
            )

        total_length = points[-1].s_m - points[0].s_m
        return ElegantOutput(
            result=SimulationResult(
                status="ok",
                incoming=points[0],
                outgoing=points[-1],
                per_element=points,
                total_length_m=total_length,
                warnings=lte_warnings,
            ),
            per_element_full=full_points,
            twiss_scalars=twiss_scalars,
        )


def _empty_failed(beam: BeamInput, *, warnings: list[str], error: str) -> ElegantOutput:
    """Build a status='failed' ElegantOutput with a zero-length placeholder."""
    from ..models import TwissPoint
    from ..simulation import total_energy_eV

    placeholder = TwissPoint(
        s_m=0.0,
        beta_x_m=beam.twiss_x.beta_m,
        alpha_x=beam.twiss_x.alpha,
        beta_y_m=beam.twiss_y.beta_m,
        alpha_y=beam.twiss_y.alpha,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=total_energy_eV(beam.particle, beam.energy_eV),
        dispersion_x_m=beam.twiss_x.dispersion_m,
        dispersion_y_m=beam.twiss_y.dispersion_m,
    )
    return ElegantOutput(
        result=SimulationResult(
            status="failed",
            incoming=placeholder,
            outgoing=placeholder,
            per_element=[placeholder],
            total_length_m=0.0,
            warnings=warnings,
            error=error,
        )
    )


register_backend(ElegantBackend())
