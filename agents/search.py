"""Variants C and C*: non-LLM search over a discretized plan library (SPEC.md §9.3).

C* evaluates every feasible plan on every forecast sample (unbudgeted reference ceiling).
C runs successive halving under the per-decision rollout budget: every surviving plan is
evaluated on the same leading samples, the best 1/eta survive, and survivors receive
eta times more samples, until one plan remains, the samples run out, or the budget does.
Both choose by mean objective; the 90th-percentile tail is reported alongside.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from counterfactual.branches import BranchManager, Plan, RolloutBudget
from counterfactual.evaluate import Objective, PlanEvaluation, summarize
from counterfactual.snapshots import take_snapshot
from simulation.actions import Action, StartRepair
from simulation.config import PlanLibraryConfig, SearchConfig
from simulation.forecast import Forecaster
from simulation.mismatch import PlanningModel
from simulation.replan import Policy, ReplanRule
from simulation.state import Observation


def plan_library(cfg: PlanLibraryConfig, obs: Observation) -> list[Plan]:
    """All library plans for this observation; the no-change baseline is always first."""
    baseline = Plan(restriction=obs.restriction)
    repairs: list[str | None] = [None]
    if cfg.include_repairs:
        repairs += [r.id for r in obs.repairs if r.status == "available"]
    imports: list[tuple[float, int] | None] = [None, *((i.volume_ml, i.days) for i in cfg.imports)]
    plans = [baseline]
    for level in cfg.restriction_levels:
        for rep in repairs:
            for imp in imports:
                plan = Plan(
                    restriction=level,
                    repair=rep,
                    import_volume_ml=imp[0] if imp else None,
                    import_days=imp[1] if imp else None,
                )
                if plan != baseline:
                    plans.append(plan)
    return plans


@dataclass(frozen=True, slots=True)
class DecisionReport:
    day: int
    snapshot_id: str
    method: str
    chosen_plan_id: str
    evaluations: tuple[PlanEvaluation, ...]  # every plan simulated, with its sample count
    rollouts_used: int
    decide_seconds: float
    n_feasible: int
    infeasible: tuple[tuple[str, str], ...]  # (plan_id, reason)

    def full_sample_means(self, n_samples: int) -> list[float]:
        return [e.mean for e in self.evaluations if e.n_samples == n_samples]


def _scores(
    mgr: BranchManager, plan: Plan, indices: Sequence[int], acc: dict[str, list[float]]
) -> None:
    for b in mgr.simulate(plan, indices):
        acc.setdefault(plan.plan_id, []).append(b.score)


def _pick(plans: Sequence[Plan], acc: dict[str, list[float]], k: int) -> list[Plan]:
    """Plans sorted by mean over their first ``k`` samples (ties broken by plan id)."""
    return sorted(plans, key=lambda p: (statistics.fmean(acc[p.plan_id][:k]), p.plan_id))


def exhaustive(mgr: BranchManager, plans: Sequence[Plan]) -> tuple[Plan, dict[str, list[float]]]:
    acc: dict[str, list[float]] = {}
    indices = range(mgr.n_samples)
    for p in plans:
        _scores(mgr, p, indices, acc)
    return _pick(plans, acc, mgr.n_samples)[0], acc


def halving_cost(n_plans: int, n_samples: int, s0: int, eta: int) -> int:
    """Rollouts a full successive-halving schedule would use."""
    k, n, target, cost = 0, n_plans, s0, 0
    while True:
        t = min(target, n_samples)
        cost += (t - k) * n
        k = t
        if n == 1 or k >= n_samples:
            return cost
        n = math.ceil(n / eta)
        target = k * eta


def successive_halving(
    mgr: BranchManager, plans: Sequence[Plan], eta: int
) -> tuple[Plan, dict[str, list[float]]]:
    budget = mgr.budget.remaining
    if budget is None:
        raise ValueError("successive halving needs a finite rollout budget")
    if len(plans) > budget:
        raise ValueError(f"{len(plans)} feasible plans exceed the rollout budget {budget}")
    s0 = max(
        (
            s
            for s in range(1, mgr.n_samples + 1)
            if halving_cost(len(plans), mgr.n_samples, s, eta) <= budget
        ),
        default=1,
    )
    acc: dict[str, list[float]] = {}
    survivors = list(plans)
    k, target = 0, s0
    while True:
        remaining = mgr.budget.remaining or 0
        t = min(target, mgr.n_samples, k + remaining // len(survivors))
        if t <= k:
            break
        for p in survivors:
            _scores(mgr, p, range(k, t), acc)
        k = t
        if len(survivors) == 1 or k >= mgr.n_samples:
            break
        survivors = _pick(survivors, acc, k)[: math.ceil(len(survivors) / eta)]
        target = k * eta
    return _pick(survivors, acc, k)[0], acc


class SearchPolicy:
    """Variant C (``method="halving"``) or C* (``method="exhaustive"``)."""

    def __init__(
        self,
        method: Literal["halving", "exhaustive"],
        model: PlanningModel,
        forecaster: Forecaster,
        search: SearchConfig,
        library: PlanLibraryConfig,
        objective: Objective,
        horizon_days: int,
        episode_days: int,
        config_hash: str,
        base_policy: Policy | None = None,
        replan: ReplanRule | None = None,
    ) -> None:
        self.method = method
        self._base_policy = base_policy
        self._replan = replan
        self._model = model
        self._forecaster = forecaster
        self._search = search
        self._library = library
        self._objective = objective
        self._horizon = horizon_days
        self._episode_days = episode_days
        self._config_hash = config_hash
        self.reports: list[DecisionReport] = []

    def decide(self, obs: Observation) -> Sequence[Action]:
        started = time.perf_counter()
        horizon = min(self._horizon, self._episode_days - obs.day)
        forecast = self._forecaster.forecast(obs, horizon, self._search.forecast_samples)
        snapshot = take_snapshot(obs)
        limit = self._search.rollout_budget if self.method == "halving" else None
        mgr = BranchManager(
            snapshot,
            self._model,
            forecast,
            self._objective,
            RolloutBudget(limit),
            self._config_hash,
            self._base_policy,
            self._replan,
        )
        feasible: list[Plan] = []
        infeasible: list[tuple[str, str]] = []
        for plan in plan_library(self._library, obs):
            reason = mgr.infeasibility(plan)
            if reason is None:
                feasible.append(plan)
            else:
                infeasible.append((plan.plan_id, reason))
        if self.method == "exhaustive":
            chosen, acc = exhaustive(mgr, feasible)
        else:
            chosen, acc = successive_halving(mgr, feasible, self._search.halving_eta)
        self.reports.append(
            DecisionReport(
                day=obs.day,
                snapshot_id=snapshot.snapshot_id,
                method=self.method,
                chosen_plan_id=chosen.plan_id,
                evaluations=tuple(summarize(pid, s) for pid, s in acc.items()),
                rollouts_used=mgr.budget.used,
                decide_seconds=time.perf_counter() - started,
                n_feasible=len(feasible),
                infeasible=tuple(infeasible),
            )
        )
        return chosen.actions()


def fixed_plan_library(cfg: PlanLibraryConfig, repair_ids: Sequence[str]) -> list[Plan]:
    """Every plan a fixed policy can hold: restriction x (no repair | each repair, including the
    emergency repair, which is rejected until a failure unlocks it) x import option."""
    repairs: list[str | None] = [None, *repair_ids] if cfg.include_repairs else [None]
    imports: list[tuple[float, int] | None] = [None, *((i.volume_ml, i.days) for i in cfg.imports)]
    return [
        Plan(
            restriction=level,
            repair=rep,
            import_volume_ml=imp[0] if imp else None,
            import_days=imp[1] if imp else None,
        )
        for level in cfg.restriction_levels
        for rep in repairs
        for imp in imports
    ]


class FixedPlanPolicy:
    """Re-issues the same plan at every decision point (an open-loop reference policy).

    The repair is requested only while the observation shows it ``available`` (so a started,
    done or still-locked repair does not make the gate reject the whole decision). Other
    infeasible parts (an import over the cap) make the gate reject that decision.
    """

    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    def decide(self, obs: Observation) -> Sequence[Action]:
        actions = self.plan.actions()
        if self.plan.repair is not None and not any(
            r.id == self.plan.repair and r.status == "available" for r in obs.repairs
        ):
            actions = [a for a in actions if not isinstance(a, StartRepair)]
        return actions


class NoChangePolicy:
    """Takes no action at any decision point (the no-change baseline as a whole policy)."""

    def decide(self, obs: Observation) -> Sequence[Action]:
        return ()
