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
    CheetahPerElement,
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


def test_cheetah_output_carries_widened_per_element_view():
    """CheetahOutput.per_element_full exposes bunch length, momentum spread,
    trajectory centroid, normalized emittances, and particle survival — the
    fields an LLM-written objective can read that the flat TwissPoint can't."""
    output = simulate_design_full(_proton_beam(), _drift_lattice(), backend="cheetah")
    assert isinstance(output, CheetahOutput)
    # One entry before the drift + one after = 2 total.
    assert len(output.per_element_full) == 2
    initial, final = output.per_element_full
    # Initial entry has no source element.
    assert initial.name is None
    assert initial.kind is None
    # After the drift, name/kind identify the element we just exited.
    assert final.name == "D1"
    assert final.kind == "drift"
    # Every widened field lands as a finite value on both entries.
    for entry in (initial, final):
        assert isinstance(entry, CheetahPerElement)
        assert entry.num_particles_alive > 0
        for attr in (
            "beta_x_m",
            "beta_y_m",
            "sigma_x_m",
            "sigma_y_m",
            "sigma_tau_m",
            "sigma_p",
            "mu_x_m",
            "mu_y_m",
            "emittance_x_normalized_m_rad",
            "emittance_y_normalized_m_rad",
            "energy_eV",
        ):
            value = getattr(entry, attr)
            assert isinstance(value, float)
