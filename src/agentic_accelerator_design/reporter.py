"""LLM-backed Markdown reporting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .config import LLMRuntimeConfig
from .models import ResultRecord
from .simulation import MissingDependencyError

CompletionClient = Callable[..., Any]


class LiteLLMReporter:
    """Generate a concise report from a result record using LiteLLM."""

    def __init__(self, completion_client: CompletionClient | None = None):
        self._completion_client = completion_client

    def generate(self, result: ResultRecord, config: LLMRuntimeConfig) -> str:
        client = self._completion_client or _load_litellm_completion()
        response = client(
            model=config.litellm_model,
            api_key=config.api_key,
            api_base=str(config.api_base),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write concise accelerator optimization reports in "
                        "Markdown. Do not include secrets or environment values. "
                        "Only describe artifacts from the provided artifact list."
                    ),
                },
                {
                    "role": "user",
                    "content": _build_prompt(result),
                },
            ],
        )
        return _response_text(response)


def _load_litellm_completion() -> CompletionClient:
    try:
        from litellm import completion
    except ImportError as exc:  # pragma: no cover - depends on uv sync.
        raise MissingDependencyError(
            "LLM reporting requires `litellm`; run `uv sync`."
        ) from exc
    return completion


def _build_prompt(result: ResultRecord) -> str:
    return (
        "Summarize this fixed-FODO Twiss beta matching run.\n\n"
        f"Status: {result.status}\n"
        f"Initial loss: {result.initial_loss}\n"
        f"Best loss: {result.best_loss}\n"
        f"Best parameters: {result.best_parameters}\n"
        f"Final beta: {result.final_beta}\n"
        f"Artifact names: {sorted(result.artifacts)}\n"
    )


def _response_text(response: Any) -> str:
    if isinstance(response, dict):
        return response["choices"][0]["message"]["content"]
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return message["content"]
    return message.content
