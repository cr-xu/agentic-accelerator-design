"""Low-level LLM structured-output helpers shared by all LLM-backed agents.

Calling convention
------------------
All public functions accept a ``LLMRuntimeConfig`` and return a validated
Pydantic model instance.  If the model produces malformed JSON, up to
``max_retries`` attempts are made before raising ``LLMStructuredOutputError``.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from .config import LLMRuntimeConfig


def _litellm_completion(*args, **kwargs):
    """Lazy wrapper — imports litellm only when the first LLM call is made.

    This avoids module-level litellm import, which has a side effect of loading
    .env files into os.environ during the import phase.
    """
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("litellm is not installed; run `uv sync`.") from exc
    return litellm.completion(*args, **kwargs)


M = TypeVar("M", bound=BaseModel)


class LLMStructuredOutputError(RuntimeError):
    """Raised when the LLM fails to produce valid structured output after retries."""


# ---------------------------------------------------------------------------
# Core helper
# ---------------------------------------------------------------------------


def call_llm_structured(
    prompt: str,
    system_prompt: str,
    model_cls: type[M],
    config: LLMRuntimeConfig,
    *,
    max_retries: int = 3,
) -> M:
    """Call LiteLLM and parse the response into *model_cls*.

    On parse failure the error is fed back to the model in a follow-up
    message and up to *max_retries* total attempts are made.
    """

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    last_error: str = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = _litellm_completion(
                model=config.litellm_model,
                api_key=config.api_key,
                api_base=str(config.api_base),
                messages=messages,
            )
            content = _extract_response_text(response)
            json_str = _extract_json_block(content)
            return model_cls.model_validate_json(json_str)
        except PydanticValidationError as exc:
            last_error = f"Schema mismatch: {exc}"
        except json.JSONDecodeError as exc:
            last_error = f"JSON parse error: {exc}"
        except Exception as exc:
            last_error = f"Unexpected error: {exc}"

        if attempt < max_retries:
            # Feed the error back so the model can self-correct
            messages.append(
                {"role": "assistant", "content": content if "content" in dir() else ""}
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response could not be parsed: {last_error}\n"
                        "Please respond with ONLY valid JSON matching the required schema. "
                        "Do not include any explanation or markdown — just the raw JSON object."
                    ),
                }
            )

    raise LLMStructuredOutputError(
        f"Failed to get valid {model_cls.__name__} from LLM after {max_retries} "
        f"attempts. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------


def _extract_response_text(response: Any) -> str:
    """Pull the text content from a LiteLLM completion response."""

    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return message["content"]
    return message.content


def _extract_json_block(text: str) -> str:
    """Extract JSON from LLM text that may contain markdown fences or surrounding prose."""

    text = text.strip()

    # Prefer fenced code blocks (```json ... ``` or ``` ... ```)
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()

    # Fall back: find the first { ... } or [ ... ] span
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]

    return text


# ---------------------------------------------------------------------------
# Prompt building helpers
# ---------------------------------------------------------------------------


def schema_instruction(model_cls: type[BaseModel]) -> str:
    """Build the JSON-schema section of a system prompt."""

    schema = json.dumps(model_cls.model_json_schema(), indent=2)
    return (
        "Respond with ONLY a raw JSON object (no markdown, no explanation) that "
        f"strictly conforms to this JSON Schema:\n\n{schema}"
    )
