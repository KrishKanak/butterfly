"""Variants A and A+: rule-based controllers (SPEC.md §9.3).

Threshold restrictions on storage fraction with hysteresis, plus starting repairs when
affordable. No imports. It decides only at the shared replan points and sees only the
``Observation`` and public catalogue data, exactly like every other variant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from simulation.actions import Action, SetRestriction, StartRepair
from simulation.config import (
    EMERGENCY_REPAIR_ID,
    RuleControllerConfig,
    StaticRuleConfig,
    WorldConfig,
)
from simulation.state import Observation


@dataclass(frozen=True, slots=True)
class RepairInfo:
    """Public catalogue entry. ``leakage_reduction`` is None when not published."""

    id: str
    cost_usd: float
    leakage_reduction: float | None


def public_repair_catalog(cfg: WorldConfig) -> tuple[RepairInfo, ...]:
    """Public repair catalogue. The emergency repair is listed for every family; it becomes
    available only after a failure."""
    items = [RepairInfo(r.id, r.cost_usd, r.leakage_reduction) for r in cfg.repairs]
    items.append(RepairInfo(EMERGENCY_REPAIR_ID, cfg.emergency_repair.cost_usd, None))
    return tuple(items)


class RuleController:
    def __init__(
        self,
        cfg: RuleControllerConfig,
        catalog: Sequence[RepairInfo],
        initial_budget_usd: float,
        max_concurrent_repairs: int,
    ) -> None:
        self._cfg = cfg
        self._catalog = {r.id: r for r in catalog}
        self._reserve_usd = cfg.repair_reserve_frac * initial_budget_usd
        self._max_concurrent = max_concurrent_repairs

    def level_for(self, storage_frac: float) -> int:
        c = self._cfg
        if storage_frac < c.level3_below_storage_frac:
            return 3
        if storage_frac < c.level2_below_storage_frac:
            return 2
        if storage_frac < c.level1_below_storage_frac:
            return 1
        return 0

    def restriction_level(self, storage_frac: float, current: int) -> int:
        """Tighten immediately; relax only once storage clears the threshold by the margin."""
        target = self.level_for(storage_frac)
        if target >= current:
            return target
        return max(self.level_for(storage_frac - self._cfg.relax_hysteresis_frac), target)

    def decide(self, obs: Observation) -> list[Action]:
        actions: list[Action] = []
        level = self.restriction_level(obs.storage_frac, obs.restriction)
        if level != obs.restriction:
            actions.append(SetRestriction(level=level))
        actions.extend(self._repairs(obs))
        return actions

    def _repairs(self, obs: Observation) -> list[Action]:
        active = sum(1 for r in obs.repairs if r.status == "in_progress")
        budget = obs.budget_usd
        available = [r.id for r in obs.repairs if r.status == "available" and r.id in self._catalog]

        def rank(rid: str) -> tuple[int, float]:
            info = self._catalog[rid]
            if rid == EMERGENCY_REPAIR_ID:
                return (0, 0.0)  # a failed main always comes first
            per_dollar = (info.leakage_reduction or 0.0) / max(info.cost_usd, 1.0)
            return (1, -per_dollar)

        chosen: list[Action] = []
        for rid in sorted(available, key=rank):
            if active >= self._max_concurrent:
                break
            cost = self._catalog[rid].cost_usd
            if budget - cost >= self._reserve_usd:
                chosen.append(StartRepair(project_id=rid))
                budget -= cost
                active += 1
        return chosen


class StaticRulePolicy:
    """Variant A+: hold one restriction level and start the emergency repair once a failure
    unlocks it and the budget covers it. Family-blind and reactive only to observed failures.

    This is the static rule that beat C* out of sample at the Phase 2 gate (SPEC.md v0.3 §13).
    """

    def __init__(
        self, cfg: StaticRuleConfig, catalog: Sequence[RepairInfo], max_concurrent_repairs: int
    ) -> None:
        self._cfg = cfg
        costs = {r.id: r.cost_usd for r in catalog}
        if cfg.emergency_repair and EMERGENCY_REPAIR_ID not in costs:
            raise ValueError("the repair catalogue has no emergency repair")
        self._emergency_cost_usd = costs.get(EMERGENCY_REPAIR_ID, 0.0)
        self._max_concurrent = max_concurrent_repairs

    def decide(self, obs: Observation) -> list[Action]:
        actions: list[Action] = []
        if obs.restriction != self._cfg.restriction_level:
            actions.append(SetRestriction(level=self._cfg.restriction_level))
        if self._cfg.emergency_repair:
            active = sum(1 for r in obs.repairs if r.status == "in_progress")
            unlocked = any(
                r.id == EMERGENCY_REPAIR_ID and r.status == "available" for r in obs.repairs
            )
            if (
                unlocked
                and active < self._max_concurrent
                and obs.budget_usd >= self._emergency_cost_usd
            ):
                actions.append(StartRepair(project_id=EMERGENCY_REPAIR_ID))
        return actions


def make_a_plus(cfg: StaticRuleConfig, world: WorldConfig) -> StaticRulePolicy:
    return StaticRulePolicy(cfg, public_repair_catalog(world), world.repairs_max_concurrent)
