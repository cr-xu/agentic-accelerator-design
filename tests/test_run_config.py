"""Unit tests for the run-mode config primitive."""

from agentic_accelerator_design.run_config import (
    RUN_MODE_ENV_VAR,
    RunConfig,
    load_run_config_from_env,
    max_budget,
    should_verify,
)


def test_load_defaults_to_dev_when_env_unset(monkeypatch):
    monkeypatch.delenv(RUN_MODE_ENV_VAR, raising=False)
    assert load_run_config_from_env().mode == "dev"


def test_load_reads_each_valid_mode(monkeypatch):
    for mode in ("test", "dev", "hpc"):
        monkeypatch.setenv(RUN_MODE_ENV_VAR, mode)
        assert load_run_config_from_env().mode == mode


def test_load_is_case_insensitive_and_trims_whitespace(monkeypatch):
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "  HPC  ")
    assert load_run_config_from_env().mode == "hpc"


def test_legacy_prod_alias_canonicalises_to_hpc(monkeypatch):
    """The UI rename (prod → hpc) keeps the old name as an alias so env
    vars and on-disk artifacts written before the rename still parse."""
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "prod")
    assert load_run_config_from_env().mode == "hpc"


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


def test_max_budget_is_strictest_in_test_and_loosest_in_prod():
    """Test / dev keep small ceilings so local runs can't burn compute by
    accident; prod goes very high because the LLM stopping condition (not a
    numeric cap) is what governs HPC runs. Ordering, not exact values, is
    what downstream code relies on."""
    test_cap = max_budget(RunConfig(mode="test"))
    dev_cap = max_budget(RunConfig(mode="dev"))
    prod_cap = max_budget(RunConfig(mode="prod"))
    assert test_cap < dev_cap < prod_cap
    # Prod must accept the sorts of values a long HPC run would emit.
    assert prod_cap >= 10_000
    # Test mode should still allow a small realistic BO run.
    assert test_cap >= 20
