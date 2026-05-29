"""Cheetah-backed fixed FODO simulation helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import DesignRequest, EvaluationResult, SimulationSpec, TargetBeta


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
