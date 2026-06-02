"""Tests for the LLM structured-output helpers."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import AnyUrl, BaseModel

from agentic_accelerator_design.config import LLMRuntimeConfig
from agentic_accelerator_design.llm_clients import (
    LLMStructuredOutputError,
    _extract_json_block,
    call_llm_structured,
    schema_instruction,
)
from agentic_accelerator_design.models import ParsedRequirements

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


DUMMY_CONFIG = LLMRuntimeConfig(
    model="gpt-4o",
    provider=None,
    api_key="test-key",
    api_base="https://api.example.com/v1",
)


class _Simple(BaseModel):
    x: int
    y: str


def _fake_response(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ---------------------------------------------------------------------------
# _extract_json_block
# ---------------------------------------------------------------------------


def test_extract_plain_json():
    assert _extract_json_block('{"a": 1}') == '{"a": 1}'


def test_extract_fenced_json():
    text = '```json\n{"a": 1}\n```'
    assert json.loads(_extract_json_block(text)) == {"a": 1}


def test_extract_fenced_no_lang():
    text = '```\n{"x": 2}\n```'
    assert json.loads(_extract_json_block(text)) == {"x": 2}


def test_extract_json_embedded_in_prose():
    text = 'Here is the answer: {"x": 3, "y": "hello"} — done.'
    result = _extract_json_block(text)
    assert json.loads(result) == {"x": 3, "y": "hello"}


# ---------------------------------------------------------------------------
# schema_instruction
# ---------------------------------------------------------------------------


def test_schema_instruction_contains_schema():
    instr = schema_instruction(_Simple)
    assert "JSON Schema" in instr
    assert "properties" in instr


# ---------------------------------------------------------------------------
# call_llm_structured — happy path
# ---------------------------------------------------------------------------


def test_call_llm_structured_success():
    valid_json = json.dumps({"x": 5, "y": "hello"})
    with patch(
        "agentic_accelerator_design.llm_clients._litellm_completion"
    ) as mock_comp:
        mock_comp.return_value = _fake_response(valid_json)
        result = call_llm_structured("prompt", "system", _Simple, DUMMY_CONFIG)
    assert result.x == 5
    assert result.y == "hello"


def test_call_llm_structured_with_markdown_fence():
    valid_json = "```json\n" + json.dumps({"x": 7, "y": "world"}) + "\n```"
    with patch(
        "agentic_accelerator_design.llm_clients._litellm_completion"
    ) as mock_comp:
        mock_comp.return_value = _fake_response(valid_json)
        result = call_llm_structured("prompt", "system", _Simple, DUMMY_CONFIG)
    assert result.x == 7


# ---------------------------------------------------------------------------
# call_llm_structured — retry and failure
# ---------------------------------------------------------------------------


def test_call_llm_structured_retries_on_bad_json():
    bad = "not json"
    good = json.dumps({"x": 1, "y": "ok"})
    responses = [_fake_response(bad), _fake_response(good)]
    with patch(
        "agentic_accelerator_design.llm_clients._litellm_completion"
    ) as mock_comp:
        mock_comp.side_effect = responses
        result = call_llm_structured(
            "prompt", "system", _Simple, DUMMY_CONFIG, max_retries=3
        )
    assert result.x == 1
    assert mock_comp.call_count == 2


def test_call_llm_structured_raises_after_max_retries():
    with patch(
        "agentic_accelerator_design.llm_clients._litellm_completion"
    ) as mock_comp:
        mock_comp.return_value = _fake_response("not valid json")
        with pytest.raises(LLMStructuredOutputError):
            call_llm_structured("p", "s", _Simple, DUMMY_CONFIG, max_retries=2)
    assert mock_comp.call_count == 2
