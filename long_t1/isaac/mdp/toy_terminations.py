"""Terminations for LoNG-Toy-T1-v0 (collision does not terminate unless configured)."""

from __future__ import annotations

from typing import Any

from .state import task_state
from .terminations import failure as base_failure
from .terminations import success as base_success
from .terminations import time_out as base_time_out


def toy_failure(env: Any) -> Any:
    failed = base_failure(env)
    state = task_state(env)
    if getattr(env.cfg, "terminate_on_toy_contact", False):
        failed = failed | state.in_toy_contact
    return failed


def toy_success(env: Any) -> Any:
    return base_success(env)


def toy_time_out(env: Any) -> Any:
    return base_time_out(env)
