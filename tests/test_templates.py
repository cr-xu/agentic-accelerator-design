"""Tests for the template registry."""

import pytest

from agentic_accelerator_design.templates import (
    get_template,
    supported_templates,
    template_description_for_llm,
)


def test_supported_templates_contains_fixed_fodo():
    assert "fixed_fodo" in supported_templates()


def test_get_template_returns_dict():
    meta = get_template("fixed_fodo")
    assert isinstance(meta, dict)
    assert "description" in meta
    assert "variables" in meta
    assert "geometry_bounds" in meta


def test_get_template_raises_for_unknown():
    with pytest.raises(ValueError, match="not supported"):
        get_template("nonexistent_template")


def test_template_description_for_llm_contains_fodo():
    desc = template_description_for_llm()
    assert "fixed_fodo" in desc
    assert "FODO" in desc


def test_fodo_has_correct_variables():
    meta = get_template("fixed_fodo")
    assert "qf_k1" in meta["variables"]
    assert "qd_k1" in meta["variables"]


def test_fodo_polarity_metadata():
    meta = get_template("fixed_fodo")
    pol = meta["variable_polarities"]
    assert pol["qf_k1"] == "positive"
    assert pol["qd_k1"] == "negative"
