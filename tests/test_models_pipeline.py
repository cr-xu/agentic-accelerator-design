"""Tests for new pipeline models and the design_request_from_pipeline factory."""

import pytest

from agentic_accelerator_design.models import (
    LatticeDesignTemplate,
    ParsedRequirements,
    ValidationIssue,
    ValidationResult,
    design_request_from_pipeline,
)


def _make_requirements(**kw) -> ParsedRequirements:
    defaults = dict(
        task_description="FODO beta match",
        lattice_template="fixed_fodo",
        beam_energy_eV=1e8,
        beam_emittance_x_m_rad=1e-6,
        beam_emittance_y_m_rad=1e-6,
        beam_beta_x_m=2.0,
        beam_beta_y_m=2.0,
        drift_length_m=1.0,
        quadrupole_length_m=0.2,
        final_drift_length_m=0.5,
        target_beta_x_m=3.0,
        target_beta_y_m=3.0,
    )
    defaults.update(kw)
    return ParsedRequirements(**defaults)


def _make_design(**kw) -> LatticeDesignTemplate:
    defaults = dict(
        template_name="fixed_fodo",
        drift_length_m=1.0,
        quadrupole_length_m=0.2,
        final_drift_length_m=0.5,
    )
    defaults.update(kw)
    return LatticeDesignTemplate(**defaults)


class TestParsedRequirements:
    def test_valid_construction(self):
        r = _make_requirements()
        assert r.lattice_template == "fixed_fodo"
        assert r.beam_energy_eV == pytest.approx(1e8)

    def test_positive_emittance_required(self):
        with pytest.raises(Exception):
            _make_requirements(beam_emittance_x_m_rad=-1e-6)

    def test_defaults_applied(self):
        r = _make_requirements()
        assert r.beam_alpha_x == 0.0
        assert r.random_evaluations == 5
        assert r.bayes_evaluations == 20


class TestLatticeDesignTemplate:
    def test_valid_construction(self):
        d = _make_design()
        assert d.template_name == "fixed_fodo"

    def test_positive_lengths_required(self):
        with pytest.raises(Exception):
            _make_design(drift_length_m=-1.0)


class TestDesignRequestFromPipeline:
    def test_factory_builds_valid_design_request(self):
        r = _make_requirements()
        d = _make_design()
        dr = design_request_from_pipeline(r, d)
        assert dr.template.drift_length_m == pytest.approx(1.0)
        assert dr.beam.beta_x_m == pytest.approx(2.0)
        assert dr.target.beta_x_m == pytest.approx(3.0)
        assert "qf_k1" in dr.variables
        assert "qd_k1" in dr.variables

    def test_variable_bounds_propagated(self):
        r = _make_requirements(qf_k1_upper=12.0)
        d = _make_design(qf_k1_upper=12.0)
        dr = design_request_from_pipeline(r, d)
        assert dr.variables["qf_k1"].upper == pytest.approx(12.0)

    def test_optimizer_settings_propagated(self):
        r = _make_requirements(bayes_evaluations=30)
        d = _make_design()
        dr = design_request_from_pipeline(r, d)
        assert dr.optimizer.bayes_evaluations == 30


class TestValidationResult:
    def test_passed_true_when_no_errors(self):
        vr = ValidationResult(
            validator_name="test",
            passed=True,
            issues=[
                ValidationIssue(
                    code="WARN_X", message="just a warning", severity="warning"
                )
            ],
        )
        assert vr.passed
        assert len(vr.errors) == 0
        assert len(vr.warnings) == 1

    def test_errors_property_filters_correctly(self):
        vr = ValidationResult(
            validator_name="test",
            passed=False,
            issues=[
                ValidationIssue(code="ERR_A", message="bad", severity="error"),
                ValidationIssue(code="WARN_B", message="meh", severity="warning"),
            ],
        )
        assert len(vr.errors) == 1
        assert len(vr.warnings) == 1
