"""Tests for the per-backend SimulationOutput hierarchy (M1)."""

from __future__ import annotations

from agentic_accelerator_design.models import (
    BeamInput,
    Drift,
    LatticeDesign,
    SimulationResult,
    TwissPlane,
    TwissPoint,
)
from agentic_accelerator_design.simulation import (
    simulate_design,
    simulate_design_full,
)
from agentic_accelerator_design.simulation_backends.output import (
    CheetahOutput,
    ElegantOutput,
    SimulationOutput,
)


def _placeholder_point() -> TwissPoint:
    return TwissPoint(
        s_m=0.0,
        beta_x_m=1.0,
        alpha_x=0.0,
        beta_y_m=1.0,
        alpha_y=0.0,
        sigma_x_m=0.0,
        sigma_y_m=0.0,
        energy_eV=1.0e6,
    )


def _placeholder_result() -> SimulationResult:
    pt = _placeholder_point()
    return SimulationResult(
        status="ok",
        incoming=pt,
        outgoing=pt,
        per_element=[pt],
        total_length_m=0.0,
        warnings=[],
    )


def _drift_lattice() -> LatticeDesign:
    return LatticeDesign(name="drift-only", elements=[Drift(name="D1", length_m=0.1)])


def _proton_beam() -> BeamInput:
    return BeamInput(
        particle="proton",
        energy_eV=1.0e8,
        energy_spread=1.0e-4,
        emittance_x_normalized_m_rad=1.0e-6,
        emittance_y_normalized_m_rad=1.0e-6,
        twiss_x=TwissPlane(beta_m=1.0, alpha=0.0),
        twiss_y=TwissPlane(beta_m=1.0, alpha=0.0),
    )


def test_base_class_holds_result_and_narrows_correctly():
    result = _placeholder_result()
    base = SimulationOutput(result=result)
    assert base.result is result


def test_cheetah_output_isinstance_narrows():
    output = CheetahOutput(result=_placeholder_result())
    assert isinstance(output, SimulationOutput)
    assert isinstance(output, CheetahOutput)
    assert not isinstance(output, ElegantOutput)


def test_elegant_output_isinstance_narrows():
    output = ElegantOutput(result=_placeholder_result())
    assert isinstance(output, SimulationOutput)
    assert isinstance(output, ElegantOutput)
    assert not isinstance(output, CheetahOutput)


def test_simulate_design_returns_flat_result_unchanged():
    """simulate_design must keep returning SimulationResult so today's
    ~80 test sites and ~40 source sites don't need to change."""
    result = simulate_design(_proton_beam(), _drift_lattice(), backend="cheetah")
    assert isinstance(result, SimulationResult)
    assert result.status == "ok"


def test_simulate_design_full_returns_cheetah_output():
    output = simulate_design_full(_proton_beam(), _drift_lattice(), backend="cheetah")
    assert isinstance(output, CheetahOutput)
    assert output.result.status == "ok"
