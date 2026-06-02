"""Configuration loading and LLM environment resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import AnyUrl, BaseModel

from .models import DesignRequest

GLOBAL_MODEL_ENV = "AAD_MODEL"
GLOBAL_PROVIDER_ENV = "AAD_PROVIDER"
GLOBAL_API_KEY_ENV = "AAD_API_KEY"
GLOBAL_API_BASE_ENV = "AAD_API_BASE"
REPORT_MODEL_ENV = "AAD_REPORT_MODEL"
REPORT_PROVIDER_ENV = "AAD_REPORT_PROVIDER"
REPORT_API_KEY_ENV = "AAD_REPORT_API_KEY"
REPORT_API_BASE_ENV = "AAD_REPORT_API_BASE"
ARGO_API_KEY_ENV = "ARGO_API_KEY"
ARGO_API_BASE_ENV = "ARGO_BASE_URL"
ARGO_DEFAULT_API_BASE = "https://argo-bridge.cels.anl.gov"
OPENAI_COMPATIBLE_PROVIDERS = {"argo", "cborg", "stanford", "vllm", "amsc", "als-apg"}
LITELLM_PROVIDER_PREFIXES = {
    "anthropic": "anthropic",
    "google": "gemini",
    "ollama": "ollama",
    "openai": "",
}


class LLMRuntimeConfig(BaseModel):
    """Resolved LLM runtime config without exposing secrets in artifacts."""

    model: str
    provider: str | None = None
    api_key: str
    api_base: AnyUrl

    @property
    def litellm_model(self) -> str:
        return format_litellm_model_name(self.provider, self.model)


def load_request_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def parse_design_request(path: Path) -> DesignRequest:
    return DesignRequest.model_validate(load_request_yaml(path))


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE entries into the process environment if a file exists."""

    if not path.exists():
        return

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            raise ValueError(f"Invalid env line {line_number} in {path}: missing '='")
        key, value = line.split("=", 1)
        key = key.strip()
        value = _clean_env_value(value.strip())
        if not key:
            raise ValueError(f"Invalid env line {line_number} in {path}: empty key")
        os.environ.setdefault(key, value)


def resolve_agent_llm_config(
    agent_prefix: str,
    env: Mapping[str, str] | None = None,
) -> LLMRuntimeConfig:
    """Resolve LLM config for a named agent.

    Looks for AAD_{PREFIX}_MODEL / _PROVIDER / _API_KEY / _API_BASE first,
    then falls back to the global AAD_MODEL etc. vars.

    agent_prefix examples: "PARSER", "PLANNER", "SIM_BUILDER", "OPT_CONFIG"
    """

    values = env if env is not None else os.environ
    p = agent_prefix.upper()
    model = values.get(f"AAD_{p}_MODEL") or values.get(GLOBAL_MODEL_ENV)
    raw_provider = values.get(f"AAD_{p}_PROVIDER") or values.get(GLOBAL_PROVIDER_ENV)
    api_key = values.get(f"AAD_{p}_API_KEY") or values.get(GLOBAL_API_KEY_ENV)
    api_base = values.get(f"AAD_{p}_API_BASE") or values.get(GLOBAL_API_BASE_ENV)
    provider = _resolve_provider(raw_provider, api_base)

    if provider == "argo":
        api_base = api_base or values.get(ARGO_API_BASE_ENV) or ARGO_DEFAULT_API_BASE
        api_key = _resolve_argo_api_key(api_key, values)

    missing = []
    if not model:
        missing.append(f"AAD_{p}_MODEL or {GLOBAL_MODEL_ENV}")
    if not api_key:
        missing.append(f"AAD_{p}_API_KEY or {GLOBAL_API_KEY_ENV}")
    if not api_base:
        missing.append(f"AAD_{p}_API_BASE or {GLOBAL_API_BASE_ENV}")
    if missing:
        raise RuntimeError(
            f"Missing LLM config for agent '{agent_prefix}': " + ", ".join(missing)
        )

    return LLMRuntimeConfig(
        model=model,
        provider=provider,
        api_key=api_key,
        api_base=api_base,
    )


def resolve_parser_llm_config(env: Mapping[str, str] | None = None) -> LLMRuntimeConfig:
    return resolve_agent_llm_config("PARSER", env)


def resolve_planner_llm_config(
    env: Mapping[str, str] | None = None,
) -> LLMRuntimeConfig:
    return resolve_agent_llm_config("PLANNER", env)


def resolve_sim_builder_llm_config(
    env: Mapping[str, str] | None = None,
) -> LLMRuntimeConfig:
    return resolve_agent_llm_config("SIM_BUILDER", env)


def resolve_opt_config_llm_config(
    env: Mapping[str, str] | None = None,
) -> LLMRuntimeConfig:
    return resolve_agent_llm_config("OPT_CONFIG", env)


def resolve_report_llm_config(
    env: Mapping[str, str] | None = None,
) -> LLMRuntimeConfig:
    """Resolve reporter config from reporter-specific vars with global fallback."""

    values = env if env is not None else os.environ
    model = values.get(REPORT_MODEL_ENV) or values.get(GLOBAL_MODEL_ENV)
    raw_provider = values.get(REPORT_PROVIDER_ENV) or values.get(GLOBAL_PROVIDER_ENV)
    api_key = values.get(REPORT_API_KEY_ENV) or values.get(GLOBAL_API_KEY_ENV)
    api_base = values.get(REPORT_API_BASE_ENV) or values.get(GLOBAL_API_BASE_ENV)
    provider = _resolve_provider(raw_provider, api_base)

    if provider == "argo":
        api_base = api_base or values.get(ARGO_API_BASE_ENV) or ARGO_DEFAULT_API_BASE
        api_key = _resolve_argo_api_key(api_key, values)

    missing = []
    if not model:
        missing.append(f"{REPORT_MODEL_ENV} or {GLOBAL_MODEL_ENV}")
    if not api_key:
        missing.append(f"{REPORT_API_KEY_ENV} or {GLOBAL_API_KEY_ENV}")
    if not api_base:
        missing.append(f"{REPORT_API_BASE_ENV} or {GLOBAL_API_BASE_ENV}")
    if missing:
        raise RuntimeError(
            "Missing LLM reporter environment configuration: " + ", ".join(missing)
        )

    return LLMRuntimeConfig(
        model=model,
        provider=provider,
        api_key=api_key,
        api_base=api_base,
    )


def format_litellm_model_name(provider: str | None, model: str) -> str:
    """Map provider/model config to the model string LiteLLM expects."""

    if not provider:
        return model

    provider = provider.lower()
    if provider in OPENAI_COMPATIBLE_PROVIDERS:
        if model.startswith("openai/"):
            return model
        return f"openai/{model}"

    prefix = LITELLM_PROVIDER_PREFIXES.get(provider)
    if prefix is None:
        return f"{provider}/{model}"
    if prefix == "":
        return model
    if model.startswith(f"{prefix}/"):
        return model
    return f"{prefix}/{model}"


def _clean_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if value == "{$USER}":
        value = "${USER}"
    return os.path.expandvars(value)


def _resolve_provider(raw_provider: str | None, api_base: str | None) -> str | None:
    if raw_provider:
        return raw_provider.lower()
    if api_base and "argo" in api_base.lower():
        return "argo"
    return None


def _resolve_argo_api_key(
    configured_api_key: str | None,
    values: Mapping[str, str],
) -> str | None:
    if configured_api_key and configured_api_key not in {"$USER", "${USER}", "{$USER}"}:
        return configured_api_key
    return values.get(ARGO_API_KEY_ENV) or values.get("USER")
