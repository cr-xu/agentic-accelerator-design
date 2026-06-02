"""Tests for the seven validation layers."""

from __future__ import annotations

import pytest

from agentic_accelerator_design.models import (
    BeamTwiss,
    DesignRequest,
    DesignVariable,
    FodoTemplate,
    LatticeDesignTemplate,
    OptimizationSpec,
    OptimizerConfig,
    ParsedRequirements,
    ResultRecord,
    RunSpec,
    SimulationSpec,
    TargetBeta,
    design_request_from_pipeline,
)
from agentic_accelerator_design.validators import (
    ExecutionValidator,
    OptimizationValidator,
    PhysicsSanityValidator,
    PipelineValidationError,
    ResultValidator,
    SchemaValidator,
    SimulationValidator,
    TemplateValidator,
    ValidationPipeline,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_requirements(**overrides) -> ParsedRequirements:
    defaults = dict(
        task_description="Match beta functions in a FODO cell",
        lattice_template="fixed_fodo",
        beam_energy_eV=1e8,
        beam_emittance_x_m_rad=1e-6,
        beam_emittance_y_m_rad=1e-6,
        beam_beta_x_m=2.0,
        beam_beta_y_m=2.0,
        beam_alpha_x=0.0,
        beam_alpha_y=0.0,
        drift_length_m=1.0,
        quadrupole_length_m=0.2,
        final_drift_length_m=0.5,
        target_beta_x_m=3.0,
        target_beta_y_m=3.0,
        qf_k1_lower=0.0,
        qf_k1_upper=8.0,
        qf_k1_initial=2.0,
        qd_k1_lower=-8.0,
        qd_k1_upper=0.0,
        qd_k1_initial=-2.0,
        random_evaluations=5,
        bayes_evaluations=10,
    )
    defaults.update(overrides)
    return ParsedRequirements(**defaults)


def make_design(**overrides) -> LatticeDesignTemplate:
    defaults = dict(
        template_name="fixed_fodo",
        drift_length_m=1.0,
        quadrupole_length_m=0.2,
        final_drift_length_m=0.5,
        qf_k1_lower=0.0,
        qf_k1_upper=8.0,
        qf_k1_initial=2.0,
        qd_k1_lower=-8.0,
        qd_k1_upper=0.0,
        qd_k1_initial=-2.0,
        rationale="Standard FODO parameterisation",
    )
    defaults.update(overrides)
    return LatticeDesignTemplate(**defaults)


def make_design_request() -> DesignRequest:
    reqs = make_requirements()
    design = make_design()
    return design_request_from_pipeline(reqs, design)


def make_opt_spec() -> OptimizationSpec:
    return OptimizationSpec(
        generator={"name": "expected_improvement", "seed": 42},
        vocs={
            "variables": {"qf_k1": [0.0, 8.0], "qd_k1": [-8.0, 0.0]},
            "objectives": {"beta_loss": "MINIMIZE"},
            "observables": ["beta_x_m", "beta_y_m"],
        },
        seed=42,
        random_evaluations=5,
        bayes_evaluations=10,
    )


# ---------------------------------------------------------------------------
# SchemaValidator
# ---------------------------------------------------------------------------


class TestSchemaValidator:
    def test_valid_requirements_passes(self):
        sv = SchemaValidator()
        r = make_requirements()
        result = sv.validate_requirements(r.model_dump(mode="json"))
        assert result.passed

    def test_missing_field_fails(self):
        sv = SchemaValidator()
        data = make_requirements().model_dump(mode="json")
        del data["beam_energy_eV"]
        result = sv.validate_requirements(data)
        assert not result.passed
        assert any("beam_energy_eV" in i.message for i in result.errors)

    def test_valid_design_passes(self):
        sv = SchemaValidator()
        result = sv.validate_design(make_design().model_dump(mode="json"))
        assert result.passed


# ---------------------------------------------------------------------------
# TemplateValidator
# ---------------------------------------------------------------------------


class TestTemplateValidator:
    def test_valid_fodo_passes(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design()
        result = tv.validate(r, d)
        assert result.passed

    def test_unknown_template_fails(self):
        tv = TemplateValidator()
        r = make_requirements(lattice_template="doublet")
        d = make_design(template_name="doublet")
        result = tv.validate(r, d)
        assert not result.passed
        assert any("UNSUPPORTED_TEMPLATE" in i.code for i in result.errors)

    def test_polarity_violation_qf(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design(qf_k1_lower=-1.0)
        result = tv.validate(r, d)
        assert not result.passed
        assert any("POLARITY_VIOLATION" in i.code for i in result.errors)

    def test_polarity_violation_qd(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design(qd_k1_upper=1.0)
        result = tv.validate(r, d)
        assert not result.passed

    def test_bounds_ordering_fail(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design(qf_k1_lower=5.0, qf_k1_upper=3.0, qf_k1_initial=4.0)
        result = tv.validate(r, d)
        assert not result.passed
        assert any("INVALID_BOUNDS" in i.code for i in result.errors)

    def test_initial_outside_bounds_fails(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design(qf_k1_initial=10.0)
        result = tv.validate(r, d)
        assert not result.passed
        assert any("INITIAL_OUT_OF_BOUNDS" in i.code for i in result.errors)

    def test_geometry_out_of_bounds_drift(self):
        tv = TemplateValidator()
        r = make_requirements()
        d = make_design(drift_length_m=50.0)  # above max 20 m
        result = tv.validate(r, d)
        assert not result.passed


# ---------------------------------------------------------------------------
# PhysicsSanityValidator
# ---------------------------------------------------------------------------


class TestPhysicsSanityValidator:
    def test_valid_config_passes(self):
        pv = PhysicsSanityValidator()
        result = pv.validate(make_requirements(), make_design())
        assert result.passed

    def test_zero_energy_rejected_by_pydantic(self):
        with pytest.raises(Exception):
            make_requirements(beam_energy_eV=0.0)

    def test_wrong_initial_polarity_fails(self):
        pv = PhysicsSanityValidator()
        r = make_requirements()
        d = make_design(qf_k1_initial=-1.0, qf_k1_lower=-2.0)
        result = pv.validate(r, d)
        assert not result.passed
        assert any("WRONG_INITIAL_POLARITY" in i.code for i in result.errors)


# ---------------------------------------------------------------------------
# SimulationValidator
# ---------------------------------------------------------------------------


class TestSimulationValidator:
    def test_valid_design_request_passes(self):
        sv = SimulationValidator()
        dr = make_design_request()
        result = sv.validate(dr)
        assert result.passed

    def test_simulation_error_captured(self, monkeypatch):
        sv = SimulationValidator()
        dr = make_design_request()

        # Force the simulation to raise
        from agentic_accelerator_design import simulation as sim_mod

        monkeypatch.setattr(
            sim_mod.FodoSimulation,
            "evaluate",
            lambda self, params: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        result = sv.validate(dr)
        assert not result.passed
        assert any("SIMULATION_RUNTIME_ERROR" in i.code for i in result.errors)


# ---------------------------------------------------------------------------
# OptimizationValidator
# ---------------------------------------------------------------------------


class TestOptimizationValidator:
    def test_valid_spec_passes(self):
        ov = OptimizationValidator()
        dr = make_design_request()
        result = ov.validate(make_opt_spec(), dr)
        assert result.passed

    def test_missing_variable_fails(self):
        ov = OptimizationValidator()
        dr = make_design_request()
        bad_spec = OptimizationSpec(
            generator={"name": "expected_improvement", "seed": 42},
            vocs={
                "variables": {"qf_k1": [0.0, 8.0]},  # qd_k1 missing
                "objectives": {"beta_loss": "MINIMIZE"},
                "observables": ["beta_x_m", "beta_y_m"],
            },
            seed=42,
            random_evaluations=5,
            bayes_evaluations=10,
        )
        result = ov.validate(bad_spec, dr)
        assert not result.passed
        assert any("MISSING_VARIABLE" in i.code for i in result.errors)

    def test_bad_objective_direction_fails(self):
        ov = OptimizationValidator()
        dr = make_design_request()
        bad_spec = OptimizationSpec(
            generator={"name": "expected_improvement", "seed": 42},
            vocs={
                "variables": {"qf_k1": [0.0, 8.0], "qd_k1": [-8.0, 0.0]},
                "objectives": {"beta_loss": "LOWER"},
                "observables": ["beta_x_m", "beta_y_m"],
            },
            seed=42,
            random_evaluations=5,
            bayes_evaluations=10,
        )
        result = ov.validate(bad_spec, dr)
        assert not result.passed
        assert any("INVALID_OBJECTIVE_DIRECTION" in i.code for i in result.errors)

    def test_inverted_bounds_fails(self):
        ov = OptimizationValidator()
        dr = make_design_request()
        bad_spec = OptimizationSpec(
            generator={"name": "expected_improvement", "seed": 42},
            vocs={
                "variables": {"qf_k1": [8.0, 0.0], "qd_k1": [-8.0, 0.0]},
                "objectives": {"beta_loss": "MINIMIZE"},
                "observables": ["beta_x_m", "beta_y_m"],
            },
            seed=42,
            random_evaluations=5,
            bayes_evaluations=10,
        )
        result = ov.validate(bad_spec, dr)
        assert not result.passed


# ---------------------------------------------------------------------------
# ResultValidator
# ---------------------------------------------------------------------------


class TestResultValidator:
    def test_valid_result_passes(self):
        rv = ResultValidator()
        dr = make_design_request()
        result = ResultRecord(
            status="success",
            initial_loss=3.0,
            best_loss=0.01,
            best_parameters={"qf_k1": 4.0, "qd_k1": -7.0},
            final_beta={"beta_x_m": 3.1, "beta_y_m": 2.9},
            history=[{"source": "initial"}],
        )
        vr = rv.validate(result, dr)
        assert vr.passed

    def test_failed_status_fails(self):
        rv = ResultValidator()
        dr = make_design_request()
        result = ResultRecord(status="failed", error="cheetah crashed")
        vr = rv.validate(result, dr)
        assert not vr.passed
        assert any("RUN_FAILED" in i.code for i in vr.errors)

    def test_missing_best_param_fails(self):
        rv = ResultValidator()
        dr = make_design_request()
        result = ResultRecord(
            status="success",
            initial_loss=3.0,
            best_loss=0.01,
            best_parameters={"qf_k1": 4.0},  # qd_k1 missing
            final_beta={"beta_x_m": 3.0, "beta_y_m": 3.0},
            history=[{}],
        )
        vr = rv.validate(result, dr)
        assert not vr.passed
        assert any("MISSING_BEST_PARAM" in i.code for i in vr.errors)

    def test_poor_convergence_warns(self):
        rv = ResultValidator()
        dr = make_design_request()
        result = ResultRecord(
            status="success",
            initial_loss=3.0,
            best_loss=2.0,  # only 33% reduction → warn
            best_parameters={"qf_k1": 4.0, "qd_k1": -7.0},
            final_beta={"beta_x_m": 3.0, "beta_y_m": 3.0},
            history=[{}],
        )
        vr = rv.validate(result, dr)
        assert vr.passed  # warnings don't fail
        assert any("POOR_CONVERGENCE" in i.code for i in vr.warnings)


# ---------------------------------------------------------------------------
# ValidationPipeline
# ---------------------------------------------------------------------------


class TestValidationPipeline:
    def test_validate_requirements_returns_model(self):
        p = ValidationPipeline()
        r = make_requirements()
        parsed = p.validate_requirements(r.model_dump(mode="json"))
        assert isinstance(parsed, ParsedRequirements)
        assert parsed.beam_energy_eV == 1e8

    def test_validate_requirements_raises_on_bad_data(self):
        p = ValidationPipeline()
        with pytest.raises(PipelineValidationError):
            p.validate_requirements({"lattice_template": "fixed_fodo"})

    def test_validate_design_raises_on_unsupported_template(self):
        p = ValidationPipeline()
        r = make_requirements()
        d = make_design(template_name="unknown")
        with pytest.raises(PipelineValidationError):
            p.validate_design(d.model_dump(mode="json"), r)
