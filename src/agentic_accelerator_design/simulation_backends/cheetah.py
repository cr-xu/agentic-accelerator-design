"""Cheetah simulation backend."""

from __future__ import annotations

import math
import os
from typing import Any

# Must run BEFORE any torch/cheetah import; combined with
# torch.use_deterministic_algorithms below, gives reproducible best_loss
# within a single host.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from ..models import BeamInput, LatticeDesign, SimulationResult, TwissPoint
from ..simulation import (
    REST_MASS_eV,
    corrector_field_integral_to_angle,
    field_to_bend_angle,
    gradient_to_k1,
    sextupole_gradient_to_k2,
    solenoid_field_to_k,
    total_energy_eV,
)
from . import register_backend
from .output import CheetahOutput, CheetahPerElement

DEFAULT_NUM_PARTICLES = 2000


def _as_float(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _build_cheetah_element(
    el, cheetah, torch, total_energy_eV_: float, particle: str
) -> tuple[Any, str | None]:
    L = torch.tensor(el.length_m)
    name = el.name
    kind = el.kind
    if kind == "drift":
        return cheetah.Drift(length=L, name=name), None
    if kind == "quadrupole":
        k1 = (
            el.k1_1_per_m2
            if el.k1_1_per_m2 is not None
            else gradient_to_k1(el.gradient_T_per_m, total_energy_eV_, particle)
        )
        return cheetah.Quadrupole(length=L, k1=torch.tensor(k1), name=name), None
    if kind == "sextupole":
        k2 = (
            el.k2_1_per_m3
            if el.k2_1_per_m3 is not None
            else sextupole_gradient_to_k2(
                el.gradient2_T_per_m2, total_energy_eV_, particle
            )
        )
        # At linear order a Sextupole is a drift; rely on Cheetah's default
        # second-order tracking so k2 actually affects the beam.
        return (
            cheetah.Sextupole(length=L, k2=torch.tensor(k2), name=name),
            None,
        )
    if kind == "octupole":
        return cheetah.Drift(length=L, name=name), None
    if kind == "dipole":
        angle = (
            el.bend_angle_rad
            if el.bend_angle_rad is not None
            else field_to_bend_angle(
                el.field_T, el.length_m, total_energy_eV_, particle
            )
        )
        return (
            cheetah.Dipole(
                length=L,
                angle=torch.tensor(angle),
                dipole_e1=torch.tensor(el.edge_angle_in_rad),
                dipole_e2=torch.tensor(el.edge_angle_out_rad),
                gap=torch.tensor(el.gap_m),
                fringe_integral=torch.tensor(el.fringe_field_integral),
                name=name,
            ),
            None,
        )
    if kind == "solenoid":
        k = (
            el.k_1_per_m
            if el.k_1_per_m is not None
            else solenoid_field_to_k(el.field_T, total_energy_eV_, particle)
        )
        return cheetah.Solenoid(length=L, k=torch.tensor(k), name=name), None
    if kind == "cavity":
        return (
            cheetah.Cavity(
                length=L,
                voltage=torch.tensor(el.voltage_V),
                phase=torch.tensor(el.phase_rad),
                frequency=torch.tensor(el.frequency_Hz),
                name=name,
            ),
            None,
        )
    if kind == "hcor":
        angle = _corrector_angle(el, total_energy_eV_, particle)
        return (
            cheetah.HorizontalCorrector(length=L, angle=torch.tensor(angle), name=name),
            None,
        )
    if kind == "vcor":
        angle = _corrector_angle(el, total_energy_eV_, particle)
        return (
            cheetah.VerticalCorrector(length=L, angle=torch.tensor(angle), name=name),
            None,
        )
    if kind in {"monitor", "marker"}:
        return cheetah.Drift(length=L, name=name), None
    raise ValueError(f"Unknown element kind: {kind!r}")


def _corrector_angle(el, total_energy_eV_: float, particle: str) -> float:
    if el.angle_rad is not None:
        return el.angle_rad
    if el.field_integral_T_m is not None:
        return corrector_field_integral_to_angle(
            el.field_integral_T_m, total_energy_eV_, particle
        )
    return 0.0


def _twiss_point(beam: Any, s: float) -> TwissPoint:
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


def _safe_dispersion(beam: Any, attr: str) -> float:
    # Collapse nan/inf to 0.0 rather than poisoning downstream chromaticity
    # metrics; ParticleBeam exposes it as a sample moment and can return junk.
    value = getattr(beam, attr, None)
    if value is None:
        return 0.0
    v = _as_float(value)
    return v if math.isfinite(v) else 0.0


def _safe_moment(beam: Any, attr: str) -> float:
    """Read a scalar beam moment as a finite float, coercing missing / non-finite
    values to 0.0. Cheetah exposes sample moments that can be nan on tiny beams
    or when a Cheetah version doesn't carry the attribute; either way we don't
    want to poison an objective function with a nan."""
    value = getattr(beam, attr, None)
    if value is None:
        return 0.0
    v = _as_float(value)
    return v if math.isfinite(v) else 0.0


def _num_particles(beam: Any) -> int:
    """Best-effort count of particles carried by the beam. Zero when the
    attribute isn't there (ParameterBeam doesn't carry individual particles)."""
    value = getattr(beam, "num_particles", None)
    if value is None:
        return 0
    try:
        return int(_as_float(value))
    except (ValueError, TypeError):
        return 0


def _cheetah_per_element(beam: Any, s: float, src: Any | None) -> CheetahPerElement:
    """Widened Cheetah per-element view exposing everything the tracked beam
    computes for free — bunch length, momentum spread, trajectory centroid,
    normalized emittances, particle-survival count. ``src`` is the source
    lattice element the beam just exited (None for the initial-beam entry)."""
    return CheetahPerElement(
        s_m=float(s),
        name=src.name if src is not None else None,
        kind=src.kind if src is not None else None,
        beta_x_m=_as_float(beam.beta_x),
        beta_y_m=_as_float(beam.beta_y),
        alpha_x=_as_float(beam.alpha_x),
        alpha_y=_as_float(beam.alpha_y),
        sigma_x_m=_as_float(beam.sigma_x),
        sigma_y_m=_as_float(beam.sigma_y),
        sigma_tau_m=_safe_moment(beam, "sigma_tau"),
        sigma_p=_safe_moment(beam, "sigma_p"),
        mu_x_m=_safe_moment(beam, "mu_x"),
        mu_y_m=_safe_moment(beam, "mu_y"),
        dispersion_x_m=_safe_dispersion(beam, "dispersion_x"),
        dispersion_y_m=_safe_dispersion(beam, "dispersion_y"),
        emittance_x_normalized_m_rad=_safe_moment(beam, "normalized_emittance_x"),
        emittance_y_normalized_m_rad=_safe_moment(beam, "normalized_emittance_y"),
        energy_eV=_as_float(beam.energy),
        num_particles_alive=_num_particles(beam),
    )


_SUPPORTED_KINDS: set[str] = {
    "drift",
    "quadrupole",
    "sextupole",
    "octupole",
    "dipole",
    "solenoid",
    "cavity",
    "hcor",
    "vcor",
    "monitor",
    "marker",
}


class CheetahBackend:
    """Cheetah + PyTorch particle-tracking backend."""

    name = "cheetah"

    def is_available(self) -> tuple[bool, str]:
        try:
            import cheetah  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            return False, f"cheetah/torch not importable: {exc}"
        return True, ""

    def supported_kinds(self) -> set[str]:
        return set(_SUPPORTED_KINDS)

    def simulate(
        self,
        beam: BeamInput,
        lattice: LatticeDesign,
        *,
        seed: int = 0,
        num_particles: int = DEFAULT_NUM_PARTICLES,
        matched: bool = False,
    ) -> CheetahOutput:
        from ..simulation import MissingDependencyError

        if matched:
            # Cheetah exposes first_order_transfer_map but has no closed-
            # orbit / periodic solver. Ring runs must route to Elegant —
            # see plan/BackendChoice.md.
            raise NotImplementedError(
                "CheetahBackend does not support matched=True (ring / periodic "
                "solution). Route ring runs to the Elegant backend, or add a "
                "manual one-turn-matrix diagonalization path to Cheetah "
                "(see plan/BackendChoice.md)."
            )

        try:
            import cheetah
            import torch
        except ImportError as exc:  # pragma: no cover - depends on uv sync.
            raise MissingDependencyError(
                "Simulation requires `cheetah-accelerator`; run `uv sync`."
            ) from exc

        # warn_only=True because botorch uses a few ops without a deterministic kernel.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except RuntimeError, AttributeError:
            pass
        torch.manual_seed(seed)

        total_e = total_energy_eV(beam.particle, beam.energy_eV)
        rest = REST_MASS_eV[beam.particle]
        gamma = total_e / rest
        beta_rel = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma * gamma)))
        if beta_rel <= 0:
            raise ValueError(
                f"Kinetic energy {beam.energy_eV} eV is too low for {beam.particle}"
            )

        eps_x = beam.emittance_x_normalized_m_rad / (beta_rel * gamma)
        eps_y = beam.emittance_y_normalized_m_rad / (beta_rel * gamma)

        # Floor sigma_p so the 6x6 covariance stays positive-definite for Cheetah's
        # Cholesky-based sampler; 1e-12 is numerically negligible downstream.
        sigma_p_floor = max(float(beam.energy_spread), 1.0e-12)
        incoming = cheetah.ParticleBeam.from_twiss(
            num_particles=num_particles,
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
            sigma_p=torch.tensor(sigma_p_floor),
            energy=torch.tensor(total_e),
            species=cheetah.Species(beam.particle),
        )

        warnings: list[str] = []
        elements = []
        for el in lattice.elements:
            ch_el, warn = _build_cheetah_element(
                el, cheetah, torch, total_e, beam.particle
            )
            elements.append(ch_el)
            if warn:
                warnings.append(warn)

        points = [_twiss_point(incoming, 0.0)]
        full_points = [_cheetah_per_element(incoming, 0.0, None)]
        current = incoming
        s = 0.0
        for ch_el, src in zip(elements, lattice.elements):
            try:
                current = ch_el.track(current)
            except Exception as exc:
                return CheetahOutput(
                    result=SimulationResult(
                        status="failed",
                        incoming=points[0],
                        outgoing=points[-1],
                        per_element=points,
                        total_length_m=s,
                        warnings=warnings,
                        error=f"Tracking failed at element {src.name!r}: {exc}",
                    ),
                    per_element_full=full_points,
                )
            s += src.length_m
            pt = _twiss_point(current, s)
            points.append(pt)
            full_points.append(_cheetah_per_element(current, s, src))
            if not (math.isfinite(pt.beta_x_m) and math.isfinite(pt.beta_y_m)):
                return CheetahOutput(
                    result=SimulationResult(
                        status="failed",
                        incoming=points[0],
                        outgoing=pt,
                        per_element=points,
                        total_length_m=s,
                        warnings=warnings,
                        error=(
                            f"Beam envelope diverged after element {src.name!r} "
                            f"(beta_x={pt.beta_x_m}, beta_y={pt.beta_y_m})"
                        ),
                    ),
                    per_element_full=full_points,
                )

        return CheetahOutput(
            result=SimulationResult(
                status="ok",
                incoming=points[0],
                outgoing=points[-1],
                per_element=points,
                total_length_m=s,
                warnings=warnings,
            ),
            per_element_full=full_points,
        )


register_backend(CheetahBackend())
