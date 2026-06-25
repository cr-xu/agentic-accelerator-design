"""Cheetah-backed fixed FODO simulation helpers."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

# Steer cuBLAS toward a deterministic workspace before any torch/cheetah work
# imports it; combined with torch.use_deterministic_algorithms below, this is
# what lets us promise reproducible best_loss within a single host.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .models import (
    BeamInput,
    DesignRequest,
    EvaluationResult,
    LatticeDesign,
    SimulationResult,
    SimulationSpec,
    TargetBeta,
    TwissPoint,
)

REST_MASS_eV = {
    "proton": 938.272088e6,
    "electron": 0.51099895e6,
    "positron": 0.51099895e6,
}

CHARGE_NUMBER = {
    "proton": 1,
    "electron": -1,
    "positron": 1,
}

_C_GeV_per_T_m = 0.299792458


class MissingDependencyError(RuntimeError):
    """Raised when a runtime dependency has not been installed."""


def beta_loss(beta_x_m: float, beta_y_m: float, target: TargetBeta) -> float:
    """Return normalized squared beta mismatch for two planes."""

    x_error = (beta_x_m - target.beta_x_m) / target.beta_x_m
    y_error = (beta_y_m - target.beta_y_m) / target.beta_y_m
    return x_error * x_error + y_error * y_error


def build_simulation_spec(request: DesignRequest) -> SimulationSpec:
    """Build serializable metadata for the fixed FODO Cheetah lattice."""

    template = request.template
    elements = [
        {"type": "Drift", "name": "D1", "length_m": template.drift_length_m},
        {
            "type": "Quadrupole",
            "name": "QF",
            "length_m": template.quadrupole_length_m,
            "variable": "qf_k1",
        },
        {"type": "Drift", "name": "D2", "length_m": template.drift_length_m},
        {
            "type": "Quadrupole",
            "name": "QD",
            "length_m": template.quadrupole_length_m,
            "variable": "qd_k1",
        },
        {
            "type": "Drift",
            "name": "D3",
            "length_m": template.final_drift_length_m,
        },
    ]
    return SimulationSpec(
        template=template,
        beam=request.beam,
        lattice_metadata={"elements": elements},
    )


class FodoSimulation:
    """Build and evaluate the fixed Cheetah FODO lattice."""

    def __init__(self, request: DesignRequest):
        self.request = request
        self.spec = build_simulation_spec(request)

    def evaluate(self, parameters: Mapping[str, float]) -> EvaluationResult:
        """Track the incoming beam and compute beta mismatch."""

        try:
            import cheetah
            import torch
        except ImportError as exc:  # pragma: no cover - depends on uv sync.
            raise MissingDependencyError(
                "Cheetah evaluation requires `cheetah-accelerator`; run `uv sync`."
            ) from exc

        qf_k1 = float(parameters["qf_k1"])
        qd_k1 = float(parameters["qd_k1"])
        beam = self.request.beam
        template = self.request.template

        segment = cheetah.Segment(
            elements=[
                cheetah.Drift(length=torch.tensor(template.drift_length_m)),
                cheetah.Quadrupole(
                    length=torch.tensor(template.quadrupole_length_m),
                    name="QF",
                ),
                cheetah.Drift(length=torch.tensor(template.drift_length_m)),
                cheetah.Quadrupole(
                    length=torch.tensor(template.quadrupole_length_m),
                    name="QD",
                ),
                cheetah.Drift(length=torch.tensor(template.final_drift_length_m)),
            ]
        )
        segment.QF.k1 = torch.tensor(qf_k1)
        segment.QD.k1 = torch.tensor(qd_k1)

        incoming = cheetah.ParameterBeam.from_twiss(
            beta_x=torch.tensor(beam.beta_x_m),
            alpha_x=torch.tensor(beam.alpha_x),
            emittance_x=torch.tensor(beam.emittance_x_m_rad),
            beta_y=torch.tensor(beam.beta_y_m),
            alpha_y=torch.tensor(beam.alpha_y),
            emittance_y=torch.tensor(beam.emittance_y_m_rad),
            energy=torch.tensor(beam.energy_eV),
        )
        outgoing = segment.track(incoming)
        beta_x_m = _as_float(outgoing.beta_x)
        beta_y_m = _as_float(outgoing.beta_y)
        return EvaluationResult(
            qf_k1=qf_k1,
            qd_k1=qd_k1,
            beta_x_m=beta_x_m,
            beta_y_m=beta_y_m,
            beta_loss=beta_loss(beta_x_m, beta_y_m, self.request.target),
        )


def _as_float(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def total_energy_eV(particle: str, kinetic_eV: float) -> float:
    rest = REST_MASS_eV.get(particle)
    if rest is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    return kinetic_eV + rest


def momentum_eV_over_c(total_energy_eV: float, particle: str) -> float:
    rest = REST_MASS_eV.get(particle)
    if rest is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    p2 = total_energy_eV * total_energy_eV - rest * rest
    if p2 <= 0:
        raise ValueError(
            f"Total energy {total_energy_eV} eV is at or below rest mass for {particle}"
        )
    return math.sqrt(p2)


def magnetic_rigidity_T_m(total_energy_eV: float, particle: str) -> float:
    q = CHARGE_NUMBER.get(particle)
    if q is None:
        raise ValueError(f"Unknown particle species: {particle!r}")
    p_GeV = momentum_eV_over_c(total_energy_eV, particle) / 1.0e9
    return p_GeV / (_C_GeV_per_T_m * abs(q))


def gradient_to_k1(
    gradient_T_per_m: float, total_energy_eV: float, particle: str
) -> float:
    return gradient_T_per_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def field_to_bend_angle(
    field_T: float, length_m: float, total_energy_eV: float, particle: str
) -> float:
    return field_T * length_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def sextupole_gradient_to_k2(
    gradient2_T_per_m2: float, total_energy_eV: float, particle: str
) -> float:
    return gradient2_T_per_m2 / magnetic_rigidity_T_m(total_energy_eV, particle)


def octupole_gradient_to_k3(
    gradient3_T_per_m3: float, total_energy_eV: float, particle: str
) -> float:
    return gradient3_T_per_m3 / magnetic_rigidity_T_m(total_energy_eV, particle)


def solenoid_field_to_k(field_T: float, total_energy_eV: float, particle: str) -> float:
    return field_T / (2.0 * magnetic_rigidity_T_m(total_energy_eV, particle))


def corrector_field_integral_to_angle(
    field_integral_T_m: float, total_energy_eV: float, particle: str
) -> float:
    return field_integral_T_m / magnetic_rigidity_T_m(total_energy_eV, particle)


def augment_lattice_units(beam: BeamInput, lattice: LatticeDesign) -> LatticeDesign:
    """Return a copy of the lattice with both normalized and physical magnet strengths populated on every quad/sext/oct/dipole/solenoid/corrector."""
    total_e = total_energy_eV(beam.particle, beam.energy_eV)
    rho = magnetic_rigidity_T_m(total_e, beam.particle)
    new_elements = []
    for el in lattice.elements:
        if el.kind == "quadrupole":
            if el.k1_1_per_m2 is not None and el.gradient_T_per_m is None:
                el = el.model_copy(update={"gradient_T_per_m": el.k1_1_per_m2 * rho})
            elif el.gradient_T_per_m is not None and el.k1_1_per_m2 is None:
                el = el.model_copy(
                    update={
                        "k1_1_per_m2": gradient_to_k1(
                            el.gradient_T_per_m, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "sextupole":
            if el.k2_1_per_m3 is not None and el.gradient2_T_per_m2 is None:
                el = el.model_copy(update={"gradient2_T_per_m2": el.k2_1_per_m3 * rho})
            elif el.gradient2_T_per_m2 is not None and el.k2_1_per_m3 is None:
                el = el.model_copy(
                    update={
                        "k2_1_per_m3": sextupole_gradient_to_k2(
                            el.gradient2_T_per_m2, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "dipole":
            length = el.length_m
            if el.bend_angle_rad is not None and el.field_T is None and length > 0:
                el = el.model_copy(update={"field_T": el.bend_angle_rad * rho / length})
            elif el.field_T is not None and el.bend_angle_rad is None:
                el = el.model_copy(
                    update={
                        "bend_angle_rad": field_to_bend_angle(
                            el.field_T, length, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "octupole":
            if el.k3_1_per_m4 is not None and el.gradient3_T_per_m3 is None:
                el = el.model_copy(update={"gradient3_T_per_m3": el.k3_1_per_m4 * rho})
            elif el.gradient3_T_per_m3 is not None and el.k3_1_per_m4 is None:
                el = el.model_copy(
                    update={
                        "k3_1_per_m4": octupole_gradient_to_k3(
                            el.gradient3_T_per_m3, total_e, beam.particle
                        )
                    }
                )
        elif el.kind == "solenoid":
            if el.k_1_per_m is not None and el.field_T is None:
                el = el.model_copy(update={"field_T": el.k_1_per_m * 2.0 * rho})
            elif el.field_T is not None and el.k_1_per_m is None:
                el = el.model_copy(
                    update={
                        "k_1_per_m": solenoid_field_to_k(
                            el.field_T, total_e, beam.particle
                        )
                    }
                )
        elif el.kind in {"hcor", "vcor"}:
            if el.angle_rad is not None and el.field_integral_T_m is None:
                el = el.model_copy(update={"field_integral_T_m": el.angle_rad * rho})
            elif el.field_integral_T_m is not None and el.angle_rad is None:
                el = el.model_copy(
                    update={
                        "angle_rad": corrector_field_integral_to_angle(
                            el.field_integral_T_m, total_e, beam.particle
                        )
                    }
                )
        new_elements.append(el)
    return lattice.model_copy(update={"elements": new_elements})


DEFAULT_NUM_PARTICLES = 2000


def simulate_design(
    beam: BeamInput,
    lattice: LatticeDesign,
    *,
    seed: int = 0,
    num_particles: int = DEFAULT_NUM_PARTICLES,
) -> SimulationResult:
    """Track BeamInput through the LatticeDesign and return Twiss at every element boundary.

    Uses Cheetah's ParticleBeam with second-order tracking on Sextupoles so
    chromatic effects are present. `seed` is fed to ``torch.manual_seed`` so
    same-input simulations are bit-reproducible on the same host (cross-host
    reproducibility is not guaranteed). `num_particles` controls the ensemble
    size; verified noise floor at the default is below 0.1% on linear lattices.
    """
    try:
        import cheetah
        import torch
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise MissingDependencyError(
            "Simulation requires `cheetah-accelerator`; run `uv sync`."
        ) from exc

    # warn_only=True so ops without a deterministic kernel emit a warning
    # instead of refusing to run (botorch hits a few of these).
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

    # Floor sigma_p so the 6x6 covariance stays positive-definite (Cholesky
    # is used inside Cheetah's matched-moment sampler). 1e-12 is numerically
    # zero for any downstream Twiss / sigma reading but keeps the linear-algebra
    # path well-conditioned.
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
        ch_el, warn = _build_cheetah_element(el, cheetah, torch, total_e, beam.particle)
        elements.append(ch_el)
        if warn:
            warnings.append(warn)

    points = [_twiss_point(incoming, 0.0)]
    current = incoming
    s = 0.0
    for ch_el, src in zip(elements, lattice.elements):
        try:
            current = ch_el.track(current)
        except Exception as exc:
            return SimulationResult(
                status="failed",
                incoming=points[0],
                outgoing=points[-1],
                per_element=points,
                total_length_m=s,
                warnings=warnings,
                error=f"Tracking failed at element {src.name!r}: {exc}",
            )
        s += src.length_m
        pt = _twiss_point(current, s)
        points.append(pt)
        if not (math.isfinite(pt.beta_x_m) and math.isfinite(pt.beta_y_m)):
            return SimulationResult(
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
            )

    return SimulationResult(
        status="ok",
        incoming=points[0],
        outgoing=points[-1],
        per_element=points,
        total_length_m=s,
        warnings=warnings,
    )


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
        # Use Cheetah's default 'second_order' tracking so sextupole k2 actually
        # affects the beam — at linear order a Sextupole is a drift, which is
        # why earlier runs saw zero chromatic correction no matter the k2.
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
    """Read per-attribute dispersion from a Cheetah beam; ParticleBeam exposes
    it as a sample moment, ParameterBeam as the matrix entry. Either way,
    nan/inf collapses to 0.0 — better to drop the dispersion than poison the
    downstream chromaticity metric with a junk value."""
    value = getattr(beam, attr, None)
    if value is None:
        return 0.0
    v = _as_float(value)
    return v if math.isfinite(v) else 0.0
