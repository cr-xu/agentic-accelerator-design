"""Tests for cheetah_beam_to_beam_input."""

import pytest

from agentic_accelerator_design.ingest import (
    BeamStatisticsError,
    cheetah_beam_to_beam_input,
)


def _beam(**overrides):
    import cheetah
    import torch

    defaults = dict(
        num_particles=2000,
        beta_x=torch.tensor(5.0),
        alpha_x=torch.tensor(0.0),
        emittance_x=torch.tensor(1e-9),
        beta_y=torch.tensor(3.0),
        alpha_y=torch.tensor(0.5),
        emittance_y=torch.tensor(2e-9),
        sigma_p=torch.tensor(1e-4),
        energy=torch.tensor(1e9),
        species=cheetah.Species("electron"),
    )
    defaults.update(overrides)
    return cheetah.ParticleBeam.from_twiss(**defaults)


def test_beam_to_beam_input_recovers_input_twiss():
    beam = _beam()
    bi = cheetah_beam_to_beam_input(beam)
    assert bi.particle == "electron"
    # Total energy 1 GeV → kinetic 1e9 - 511 keV, within 1 keV.
    assert bi.energy_eV == pytest.approx(1e9 - 511e3, abs=1e3)
    assert bi.twiss_x.beta_m == pytest.approx(5.0, rel=0.05)
    assert bi.twiss_y.beta_m == pytest.approx(3.0, rel=0.05)
    assert bi.twiss_x.alpha == pytest.approx(0.0, abs=0.1)
    assert bi.twiss_y.alpha == pytest.approx(0.5, rel=0.2)
    # Normalized emittance = geometric × γβ; for 1 GeV electron ≈ 1957 → 1e-9 × 1957 = 1.957e-6
    assert bi.emittance_x_normalized_m_rad == pytest.approx(1.957e-6, rel=0.05)
    assert bi.emittance_y_normalized_m_rad == pytest.approx(3.914e-6, rel=0.05)
    assert bi.energy_spread == pytest.approx(1e-4, rel=0.1)


def test_beam_to_beam_input_rejects_unsupported_species():
    import cheetah

    class _StubBeam:
        # Duck-typed enough to reach the species check.
        beta_x = 5.0
        alpha_x = 0.0
        beta_y = 5.0
        alpha_y = 0.0
        normalized_emittance_x = 1e-6
        normalized_emittance_y = 1e-6
        sigma_p = 1e-4
        energy = 938e6

        class _S:
            name = "muon"

        species = _S()

    with pytest.raises(BeamStatisticsError, match="unsupported particle species"):
        cheetah_beam_to_beam_input(_StubBeam())


def test_beam_to_beam_input_rejects_energy_at_rest_mass():
    from agentic_accelerator_design.simulation import REST_MASS_eV

    class _StubBeam:
        beta_x = 5.0
        alpha_x = 0.0
        beta_y = 5.0
        alpha_y = 0.0
        normalized_emittance_x = 1e-6
        normalized_emittance_y = 1e-6
        sigma_p = 1e-4
        # Exactly electron rest mass → kinetic 0.
        energy = REST_MASS_eV["electron"]

        class _S:
            name = "electron"

        species = _S()

    with pytest.raises(BeamStatisticsError, match="at or below rest mass"):
        cheetah_beam_to_beam_input(_StubBeam())


def test_beam_to_beam_input_rejects_non_finite_twiss():
    class _StubBeam:
        beta_x = float("nan")
        alpha_x = 0.0
        beta_y = 5.0
        alpha_y = 0.0
        normalized_emittance_x = 1e-6
        normalized_emittance_y = 1e-6
        sigma_p = 1e-4
        energy = 1e9

        class _S:
            name = "electron"

        species = _S()

    with pytest.raises(BeamStatisticsError, match="beta_x is non-finite"):
        cheetah_beam_to_beam_input(_StubBeam())


def test_beam_to_beam_input_rejects_zero_beta():
    class _StubBeam:
        beta_x = 0.0
        alpha_x = 0.0
        beta_y = 5.0
        alpha_y = 0.0
        normalized_emittance_x = 1e-6
        normalized_emittance_y = 1e-6
        sigma_p = 1e-4
        energy = 1e9

        class _S:
            name = "electron"

        species = _S()

    with pytest.raises(BeamStatisticsError, match="beta_x must be positive"):
        cheetah_beam_to_beam_input(_StubBeam())
