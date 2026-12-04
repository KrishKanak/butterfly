"""When to replan, and the policy interface (SPEC.md §5 replan cadence).

Shared by the authoritative-world loop (``simulation.runner``) and by planning rollouts
(``simulation.rollout``), so a rollout's base policy is consulted at exactly the points the
real loop would replan.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from simulation.actions import Action
from simulation.state import Observation


class Policy(Protocol):
    def decide(self, obs: Observation) -> Sequence[Action]: ...


@runtime_checkable
class DailyObserver(Protocol):
    """Optional: a policy that also sees each day's observation (e.g. to answer
    ``get_history``). Called before ``decide`` on decision days."""

    def observe_day(self, obs: Observation) -> None: ...


@runtime_checkable
class GateObserver(Protocol):
    """Optional: a policy told the world gate's verdict on each of its decisions."""

    def on_gate_verdict(self, day: int, accepted: bool, reason: str | None) -> None: ...


class ReplanRule(Protocol):
    """The replan settings (``WorldConfig`` satisfies this)."""

    @property
    def replan_every_days(self) -> int: ...
    @property
    def replan_storage_frac(self) -> float: ...
    @property
    def replan_storage_rearm_frac(self) -> float: ...


def replan_reason(
    obs: Observation, last_replan_day: int | None, low_storage_armed: bool, rule: ReplanRule
) -> str | None:
    """Why to replan today, or None.

    The low-storage trigger fires once when storage falls below ``replan_storage_frac``
    while armed; see ``low_storage_armed_next`` for re-arming.
    """
    if last_replan_day is None:
        return "start"
    if obs.failure_day is not None and obs.failure_day == obs.day - 1:
        return "pipe_failure"
    if low_storage_armed and obs.storage_frac < rule.replan_storage_frac:
        return "low_storage"
    if obs.day - last_replan_day >= rule.replan_every_days:
        return "cadence"
    return None


def low_storage_armed_next(armed: bool, storage_frac: float, rule: ReplanRule) -> bool:
    """Disarm below the trigger level; re-arm only after recovering above the re-arm level."""
    if storage_frac < rule.replan_storage_frac:
        return False
    if storage_frac > rule.replan_storage_rearm_frac:
        return True
    return armed
