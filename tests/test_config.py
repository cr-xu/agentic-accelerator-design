import pytest

from agentic_accelerator_design.config import (
    ARGO_DEFAULT_API_BASE,
    format_litellm_model_name,
    load_env_file,
    resolve_report_llm_config,
)


def test_report_env_falls_back_to_global_values():
    config = resolve_report_llm_config(
        {
            "AAD_MODEL": "provider/model",
            "AAD_API_KEY": "secret",
            "AAD_API_BASE": "https://llm.example.test/v1",
        }
    )

    assert config.model == "provider/model"
    assert config.litellm_model == "provider/model"
    assert config.api_key == "secret"
    assert str(config.api_base).rstrip("/") == "https://llm.example.test/v1"


def test_report_env_overrides_global_values():
    config = resolve_report_llm_config(
        {
            "AAD_MODEL": "global/model",
            "AAD_API_KEY": "global-secret",
            "AAD_API_BASE": "https://global.example.test/v1",
            "AAD_REPORT_MODEL": "report/model",
            "AAD_REPORT_API_KEY": "report-secret",
            "AAD_REPORT_API_BASE": "https://report.example.test/v1",
        }
    )

    assert config.model == "report/model"
    assert config.api_key == "report-secret"
    assert str(config.api_base).rstrip("/") == "https://report.example.test/v1"


def test_missing_llm_env_fails_clearly():
    with pytest.raises(RuntimeError, match="Missing LLM reporter environment"):
        resolve_report_llm_config({})


def test_load_env_file_sets_missing_values(monkeypatch, tmp_path):
    monkeypatch.delenv("AAD_MODEL", raising=False)
    monkeypatch.setenv("AAD_API_KEY", "already-set")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# local config",
                "AAD_MODEL=provider/model",
                "AAD_API_KEY=file-secret",
                "AAD_API_BASE='https://llm.example.test/v1'",
            ]
        ),
        encoding="utf-8",
    )

    load_env_file(env_file)

    assert __import__("os").environ["AAD_MODEL"] == "provider/model"
    assert __import__("os").environ["AAD_API_KEY"] == "already-set"
    assert __import__("os").environ["AAD_API_BASE"] == "https://llm.example.test/v1"


def test_load_env_file_expands_user(monkeypatch, tmp_path):
    monkeypatch.setenv("USER", "test-user")
    monkeypatch.delenv("AAD_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AAD_API_KEY=$USER\n", encoding="utf-8")

    load_env_file(env_file)

    assert __import__("os").environ["AAD_API_KEY"] == "test-user"


def test_argo_config_maps_to_openai_compatible_litellm_model(monkeypatch):
    config = resolve_report_llm_config(
        {
            "AAD_PROVIDER": "argo",
            "AAD_MODEL": "claudesonnet45",
            "USER": "test-user",
        }
    )

    assert config.provider == "argo"
    assert config.api_key == "test-user"
    assert str(config.api_base).rstrip("/") == ARGO_DEFAULT_API_BASE
    assert config.litellm_model == "openai/claudesonnet45"


def test_argo_provider_can_be_inferred_from_base_url():
    config = resolve_report_llm_config(
        {
            "AAD_MODEL": "claudeopus47",
            "AAD_API_KEY": "test-user",
            "AAD_API_BASE": "https://apps.inside.anl.gov/argoapi/v1",
        }
    )

    assert config.provider == "argo"
    assert config.litellm_model == "openai/claudeopus47"


def test_litellm_model_mapping_for_common_providers():
    assert format_litellm_model_name("anthropic", "claude-sonnet") == (
        "anthropic/claude-sonnet"
    )
    assert format_litellm_model_name("openai", "gpt-4o") == "gpt-4o"
    assert format_litellm_model_name("argo", "claudesonnet45") == (
        "openai/claudesonnet45"
    )
