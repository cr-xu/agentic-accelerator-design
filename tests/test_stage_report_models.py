"""Schema tests for MetricValue and StageReport, plus the additive
ReportOutput.stage_reports field. Behavior-only unit tests; per-stage
emission wiring is exercised by commit 2/3 tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_accelerator_design.models import (
    MetricValue,
    ReportOutput,
    StageReport,
)

# ---------------------------------------------------------------------------
# MetricValue
# ---------------------------------------------------------------------------


def test_metric_value_construction_defaults():
    m = MetricValue(name="beta_x_out", label="β_x at exit", value=3.0)
    assert m.name == "beta_x_out"
    assert m.label == "β_x at exit"
    assert m.value == 3.0
    assert m.unit == ""
    assert m.initial is None
    assert m.sense == "lower_better"
    assert m.delta is None


def test_metric_value_delta_computed_when_initial_set():
    m = MetricValue(name="loss", label="Loss", value=0.1, initial=1.0)
    assert m.delta == pytest.approx(-0.9)


def test_metric_value_delta_none_when_initial_missing():
    m = MetricValue(name="loss", label="Loss", value=0.1)
    assert m.delta is None


def test_metric_value_coerces_int_to_float_on_value():
    m = MetricValue(name="alpha_x", label="α_x", value=0)
    assert m.value == 0.0
    assert isinstance(m.value, float)


def test_metric_value_coerces_int_to_float_on_initial():
    m = MetricValue(name="alpha_x", label="α_x", value=0.0, initial=1)
    assert m.initial == 1.0
    assert isinstance(m.initial, float)


def test_metric_value_rejects_unknown_sense():
    with pytest.raises(ValidationError):
        MetricValue(name="x", label="X", value=0.0, sense="bigger_is_better")


def test_metric_value_sense_accepts_higher_better():
    m = MetricValue(name="capture", label="Capture", value=0.9, sense="higher_better")
    assert m.sense == "higher_better"


def test_metric_value_json_roundtrip_preserves_delta():
    m = MetricValue(
        name="beta_x_out", label="β_x at exit", value=3.0, initial=10.0, unit="m"
    )
    roundtripped = MetricValue.model_validate_json(m.model_dump_json())
    dump = roundtripped.model_dump()
    assert dump["value"] == 3.0
    assert dump["initial"] == 10.0
    assert dump["delta"] == pytest.approx(-7.0)
    assert dump["unit"] == "m"


def test_metric_value_rejects_empty_name():
    with pytest.raises(ValidationError):
        MetricValue(name="", label="X", value=0.0)


def test_metric_value_rejects_empty_label():
    with pytest.raises(ValidationError):
        MetricValue(name="x", label="", value=0.0)


# ---------------------------------------------------------------------------
# StageReport
# ---------------------------------------------------------------------------


def _done_report(**overrides) -> StageReport:
    defaults = dict(
        stage_id="stage-1",
        description="Match target Twiss",
        status="done",
        initial_loss=1.0,
        best_loss=0.05,
        iterations=25,
    )
    defaults.update(overrides)
    return StageReport(**defaults)


def test_stage_report_done_construction():
    r = _done_report()
    assert r.stage_id == "stage-1"
    assert r.status == "done"
    assert r.kind == "optimizer"  # default
    assert r.metrics == []
    assert r.notes == ""
    assert r.error is None


def test_stage_report_status_enum_rejects_unknown():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="finished")


def test_stage_report_kind_enum_rejects_unknown():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="done", kind="verification")


def test_stage_report_skipped_forbids_initial_loss():
    with pytest.raises(ValidationError) as exc:
        StageReport(stage_id="s", status="skipped", initial_loss=1.0)
    assert "forbids initial_loss" in str(exc.value)


def test_stage_report_skipped_forbids_best_loss():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="skipped", best_loss=0.05)


def test_stage_report_skipped_allows_notes():
    r = StageReport(stage_id="s", status="skipped", notes="stopped by user")
    assert r.notes == "stopped by user"
    assert r.initial_loss is None
    assert r.best_loss is None


def test_stage_report_error_status_requires_error_message():
    with pytest.raises(ValidationError) as exc:
        StageReport(stage_id="s", status="error")
    assert "requires a non-empty error message" in str(exc.value)


def test_stage_report_error_status_rejects_empty_error_string():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="error", error="")


def test_stage_report_error_status_accepts_error_message():
    r = StageReport(stage_id="s", status="error", error="beam diverged")
    assert r.status == "error"
    assert r.error == "beam diverged"


def test_stage_report_rejects_empty_stage_id():
    with pytest.raises(ValidationError):
        StageReport(stage_id="", status="done")


def test_stage_report_rejects_too_long_stage_id():
    with pytest.raises(ValidationError):
        StageReport(stage_id="a" * 65, status="done")


def test_stage_report_description_length_bounded():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="done", description="a" * 401)


def test_stage_report_notes_length_bounded():
    with pytest.raises(ValidationError):
        StageReport(stage_id="s", status="done", notes="a" * 801)


def test_stage_report_accepts_metrics_list():
    r = _done_report(
        metrics=[
            MetricValue(
                name="beta_x_out", label="β_x at exit", value=3.0, initial=10.0
            ),
            MetricValue(name="alpha_x_out", label="α_x at exit", value=0.0),
        ]
    )
    assert len(r.metrics) == 2
    assert r.metrics[0].delta == pytest.approx(-7.0)


def test_stage_report_json_roundtrip_done_with_metrics():
    r = _done_report(
        metrics=[
            MetricValue(name="beta_x_out", label="β_x at exit", value=3.0, initial=10.0)
        ]
    )
    roundtripped = StageReport.model_validate_json(r.model_dump_json())
    assert roundtripped.model_dump() == r.model_dump()


def test_stage_report_json_roundtrip_skipped():
    r = StageReport(stage_id="s2", status="skipped", notes="prior stage failed")
    roundtripped = StageReport.model_validate_json(r.model_dump_json())
    assert roundtripped.model_dump() == r.model_dump()


def test_stage_report_json_roundtrip_error():
    r = StageReport(stage_id="s2", status="error", error="tracking diverged")
    roundtripped = StageReport.model_validate_json(r.model_dump_json())
    assert roundtripped.model_dump() == r.model_dump()


# ---------------------------------------------------------------------------
# ReportOutput.stage_reports (additive, default [])
# ---------------------------------------------------------------------------


def test_report_output_stage_reports_defaults_to_empty_list():
    r = ReportOutput(name="Test Run", report="body")
    assert r.stage_reports == []


def test_report_output_accepts_stage_reports_list():
    r = ReportOutput(
        name="Two-stage Run",
        report="body",
        stage_reports=[
            _done_report(stage_id="stage-1"),
            _done_report(stage_id="stage-2"),
        ],
    )
    assert [sr.stage_id for sr in r.stage_reports] == ["stage-1", "stage-2"]


def test_report_output_json_roundtrip_preserves_stage_reports_order():
    r = ReportOutput(
        name="Two-stage Run",
        report="body",
        stage_reports=[
            _done_report(stage_id="stage-1", best_loss=0.05),
            _done_report(stage_id="stage-2", best_loss=0.01),
        ],
    )
    roundtripped = ReportOutput.model_validate_json(r.model_dump_json())
    assert [sr.stage_id for sr in roundtripped.stage_reports] == [
        "stage-1",
        "stage-2",
    ]
    assert roundtripped.stage_reports[1].best_loss == 0.01


def test_report_output_legacy_json_without_stage_reports_still_parses():
    """A pre-step-4 report.json omits stage_reports entirely — the field
    must default to [] so past-run replay of legacy artifacts still loads."""
    legacy_json = '{"name": "Legacy Run", "report": "body"}'
    r = ReportOutput.model_validate_json(legacy_json)
    assert r.stage_reports == []
