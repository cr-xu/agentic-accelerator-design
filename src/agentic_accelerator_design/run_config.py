"""Run-mode primitive: dev / test / prod.

The mode is the single system-level knob every downstream policy
decision keys off — e.g. "should verification run by default", and
in the future "how long to let the LLM iterate", "which stopping
criteria to use", "which stages to gate on physics checks".

Read once per Run via load_run_config_from_env() so tests using
monkeypatch.setenv see fresh values without process restarts.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

RUN_MODE_ENV_VAR = "AAD_RUN_MODE"
DEFAULT_RUN_MODE = "dev"

RunMode = Literal["test", "dev", "prod"]

_VALID_MODES: set[str] = {"test", "dev", "prod"}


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


def load_run_config_from_env() -> RunConfig:
    """Build a RunConfig from AAD_RUN_MODE; fall back to dev on missing or bad values."""
    raw = os.environ.get(RUN_MODE_ENV_VAR, "").strip().lower()
    if not raw:
        return RunConfig(mode=DEFAULT_RUN_MODE)
    if raw not in _VALID_MODES:
        logger.warning(
            "%s=%r is not one of %s; falling back to %r",
            RUN_MODE_ENV_VAR,
            raw,
            sorted(_VALID_MODES),
            DEFAULT_RUN_MODE,
        )
        return RunConfig(mode=DEFAULT_RUN_MODE)
    return RunConfig(mode=raw)  # type: ignore[arg-type]


def should_verify(config: RunConfig) -> bool:
    """Should the post-optimization cross-backend verification run?

    Order of precedence:
      1. Explicit verify_override wins (True or False).
      2. `dev` and `prod` default to True — cross-backend physics
         validation is part of every real run.
      3. `test` defaults to False — fast iteration for the test
         suite; opt in per-test via verify_override=True.
    """
    if config.verify_override is not None:
        return config.verify_override
    return config.mode in {"dev", "prod"}
