"""Run-mode primitive: dev / test / hpc.

The mode is the single system-level knob every downstream policy
decision keys off — verification defaults, budget caps, retry caps,
and whether the pipeline runs autonomously (no human-in-the-loop
gates) or blocks on user confirmation.

Read once per Run via load_run_config_from_env() so tests using
monkeypatch.setenv see fresh values without process restarts. The
UI can also override the mode at runtime via /api/mode; that goes
through set_current_mode() below.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

RUN_MODE_ENV_VAR = "AAD_RUN_MODE"
DEFAULT_RUN_MODE = "dev"

# F1a: execution-backend selector (where simulate() runs — local in-process
# vs a remote HPC endpoint). See plan/ExecutionBackend.md. Today only
# "local" is registered; future backends (globus, slurm) plug in via the
# execution package's register_backend on import. Unknown values fall back
# to "local" with a warning at run-config load time so a typo doesn't
# crash the pipeline mid-run.
EXECUTION_BACKEND_ENV_VAR = "AAD_EXECUTION_BACKEND"
DEFAULT_EXECUTION_BACKEND = "local"

RunMode = Literal["test", "dev", "hpc"]

# ``prod`` accepted as a back-compat alias for ``hpc`` (renamed in the UI
# redesign so the mode name matches its purpose — the HPC deployment).
# Env vars, on-disk artifacts, and old test fixtures written against
# ``prod`` continue to work; internally everything canonicalises to hpc.
_VALID_MODES: set[str] = {"test", "dev", "hpc"}
_MODE_ALIASES: dict[str, str] = {"prod": "hpc"}


@dataclass(frozen=True)
class RunConfig:
    """System-level per-run configuration.

    `verify_override` is the escape hatch: a caller (test, LLM, HTTP
    client) can force verification on or off regardless of the mode
    default. None means "use mode default", which is what nearly all
    real callers will do.
    """

    mode: RunMode = DEFAULT_RUN_MODE
    verify_override: bool | None = None
    # F1a: which registered ExecutionBackend to dispatch simulate() calls
    # through. "local" is the default and always available; other
    # values must match a name registered by an execution.* module
    # (globus, slurm, ...). See plan/ExecutionBackend.md.
    execution_backend: str = DEFAULT_EXECUTION_BACKEND

    def __post_init__(self) -> None:
        # Canonicalise legacy 'prod' → 'hpc'. Dataclass is frozen so we
        # go through object.__setattr__.
        if self.mode in _MODE_ALIASES:
            object.__setattr__(self, "mode", _MODE_ALIASES[self.mode])


# Runtime override set via /api/mode from the UI mode-switcher pill.
# None means "use the env var (via load_run_config_from_env)". This is
# a module-level global on purpose — a single-tenant server + a single
# active user means the current mode is a process property, not a
# per-request one.
_current_mode: RunMode | None = None


def set_current_mode(mode: str) -> RunMode:
    """Set the runtime mode override. Raises ValueError on unknown mode."""
    global _current_mode
    canon = _canonicalize_mode(mode)
    if canon is None:
        raise ValueError(
            f"unknown mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
        )
    _current_mode = canon
    return canon


def get_current_mode() -> RunMode:
    """Effective mode — runtime override wins; falls back to env / default."""
    if _current_mode is not None:
        return _current_mode
    return load_run_config_from_env().mode


def clear_current_mode() -> None:
    """Test-only helper to reset the module-level override between runs."""
    global _current_mode
    _current_mode = None


def _canonicalize_mode(raw: str) -> RunMode | None:
    raw = raw.strip().lower()
    if not raw:
        return None
    if raw in _MODE_ALIASES:
        raw = _MODE_ALIASES[raw]
    if raw not in _VALID_MODES:
        return None
    return raw  # type: ignore[return-value]


def load_run_config_from_env() -> RunConfig:
    """Build a RunConfig from the runtime override (if set) or AAD_RUN_MODE;
    fall back to dev on missing or bad values.

    Also resolves ``AAD_EXECUTION_BACKEND`` (default ``"local"``).
    Unknown execution-backend names warn and fall back to ``"local"`` so
    a typo in production config doesn't crash the pipeline at first
    simulate call.
    """
    if _current_mode is not None:
        return RunConfig(
            mode=_current_mode, execution_backend=_load_execution_backend()
        )
    raw = os.environ.get(RUN_MODE_ENV_VAR, "")
    canon = _canonicalize_mode(raw)
    execution_backend = _load_execution_backend()
    if canon is None:
        if raw.strip():
            logger.warning(
                "%s=%r is not one of %s; falling back to %r",
                RUN_MODE_ENV_VAR,
                raw,
                sorted(_VALID_MODES),
                DEFAULT_RUN_MODE,
            )
        return RunConfig(
            mode=DEFAULT_RUN_MODE, execution_backend=execution_backend
        )
    return RunConfig(mode=canon, execution_backend=execution_backend)


def _load_execution_backend() -> str:
    """Resolve AAD_EXECUTION_BACKEND against the currently-registered
    ExecutionBackend names. Falls back to "local" with a warning on
    unknown values so the run keeps working — the safe default is the
    one that requires no external service to be reachable.
    """
    raw = os.environ.get(EXECUTION_BACKEND_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_EXECUTION_BACKEND
    # Lazy import to avoid a hard dep on the execution package at module
    # load time (keeps run_config cheap to import from test fixtures).
    from .execution import registered_execution_backend_names

    known = set(registered_execution_backend_names())
    if raw not in known:
        logger.warning(
            "%s=%r is not one of %s; falling back to %r",
            EXECUTION_BACKEND_ENV_VAR,
            raw,
            sorted(known),
            DEFAULT_EXECUTION_BACKEND,
        )
        return DEFAULT_EXECUTION_BACKEND
    return raw


def should_verify(config: RunConfig) -> bool:
    """Should the post-optimization cross-backend verification run?

    Order of precedence:
      1. Explicit verify_override wins (True or False).
      2. `dev` and `hpc` default to True — cross-backend physics
         validation is part of every real run.
      3. `test` defaults to False — fast iteration for the test
         suite; opt in per-test via verify_override=True.
    """
    if config.verify_override is not None:
        return config.verify_override
    return config.mode in {"dev", "hpc"}


# Per-mode ceilings for the user-supplied optimization budget.
# `test` and `dev` keep small caps so accidental huge runs from the local
# UI don't burn compute; `hpc` intentionally goes very high so HPC runs can
# iterate indefinitely — end-goal memory calls for hpc runs that "run for
# days or weeks" governed by the LLM's stopping condition, not a numeric cap.
_MAX_BUDGET_BY_MODE: dict[RunMode, int] = {
    "test": 50,
    "dev": 500,
    "hpc": 100_000,
}


def max_budget(config: RunConfig) -> int:
    """Ceiling on ``optimization_budget`` for the given run mode."""
    return _MAX_BUDGET_BY_MODE[config.mode]


# Step-6 per-stage retry cap: how many EXTRA attempts run_stage_plan makes
# for a stage whose judge votes retry_same_stage. Total attempts = 1 + this.
# 0 disables retries (test mode — deterministic single-attempt runs so the
# byte-parity fixtures stay stable); dev/hpc default to 2 (up to 3 tries).
_MAX_STAGE_RETRIES_BY_MODE: dict[RunMode, int] = {
    "test": 0,
    "dev": 2,
    "hpc": 2,
}


def max_stage_retries(config: RunConfig) -> int:
    """Per-stage retry cap for the given run mode. Zero disables retries."""
    return _MAX_STAGE_RETRIES_BY_MODE[config.mode]


# A2 outer-loop cap: how many times the judge can vote ``redesign_topology``
# and trigger a fresh planner call within a single run. Total lattices
# considered = 1 (initial) + this. Zero disables the redesign loop
# entirely (test mode — deterministic single-lattice runs). Dev/hpc get
# a small budget (2) so an over-eager judge can't burn LLM tokens on
# repeated topology mutations for a goal that's actually infeasible.
_MAX_PLAN_REDESIGNS_BY_MODE: dict[RunMode, int] = {
    "test": 0,
    "dev": 2,
    "hpc": 2,
}


def max_plan_redesigns(config: RunConfig) -> int:
    """A2 outer-loop cap: how many times ``redesign_topology`` verdicts can
    trigger a fresh planner call in one run. Zero disables the redesign
    loop (test mode); dev/hpc allow up to 2 redesigns per run.
    """
    return _MAX_PLAN_REDESIGNS_BY_MODE[config.mode]
