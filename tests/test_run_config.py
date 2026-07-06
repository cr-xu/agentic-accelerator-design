"""Unit tests for the run-mode config primitive."""

from agentic_accelerator_design.run_config import (
    RUN_MODE_ENV_VAR,
    RunConfig,
    load_run_config_from_env,
    should_verify,
)


def test_load_defaults_to_dev_when_env_unset(monkeypatch):
    monkeypatch.delenv(RUN_MODE_ENV_VAR, raising=False)
    assert load_run_config_from_env().mode == "dev"


def test_load_reads_each_valid_mode(monkeypatch):
    for mode in ("test", "dev", "prod"):
        monkeypatch.setenv(RUN_MODE_ENV_VAR, mode)
        assert load_run_config_from_env().mode == mode


def test_load_is_case_insensitive_and_trims_whitespace(monkeypatch):
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "  PROD  ")
    assert load_run_config_from_env().mode == "prod"


def test_load_falls_back_to_dev_on_unknown_value(monkeypatch, caplog):
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "staging")
    with caplog.at_level("WARNING"):
        config = load_run_config_from_env()
    assert config.mode == "dev"
    # Warning is logged so silent misconfig is visible in ops.
    assert any("staging" in rec.message for rec in caplog.records)


def test_should_verify_defaults_true_in_dev_and_prod():
    assert should_verify(RunConfig(mode="dev")) is True
    assert should_verify(RunConfig(mode="prod")) is True


def test_should_verify_defaults_false_in_test():
    assert should_verify(RunConfig(mode="test")) is False


def test_verify_override_wins_over_mode_default():
    # Force-off in prod (e.g. a fast-path test masquerading in prod)
    assert should_verify(RunConfig(mode="prod", verify_override=False)) is False
    # Force-on in test (e.g. an integration test that does want verification)
    assert should_verify(RunConfig(mode="test", verify_override=True)) is True
