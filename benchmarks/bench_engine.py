"""Simulation speed benchmark (SPEC.md §6: >= 2,000 simulated days per second per core).

Run single-threaded:  OMP_NUM_THREADS=1 python -m benchmarks.bench_engine

Workloads
  (a) world episodes: full 90-day episodes under Variant A (observe + policy + step);
  (b) decision: one shared forecast (10 samples) and 100 planning-model rollouts x 30 days
      (10 candidate plans x 10 samples), including belief-state construction.
Reports the median of ``repeats`` timed runs after one warm-up.
"""

from __future__ import annotations

import platform
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from agents.baselines import RuleController, public_repair_catalog
from simulation.actions import Action, OrderImport, SetRestriction, StartRepair
from simulation.config import load_agent, load_scenarios, load_world
from simulation.forecast import sample_forecast
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import make_episode, run_episode

TARGET_DAYS_PER_S = 2_000.0
DECISION_PLANS = 10
DECISION_SAMPLES = 10


@dataclass(frozen=True)
class BenchResult:
    name: str
    sim_days: int
    median_s: float

    @property
    def days_per_s(self) -> float:
        return self.sim_days / self.median_s


def _time(fn: Callable[[], int], repeats: int) -> tuple[int, float]:
    fn()  # warm-up
    times: list[float] = []
    days = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        days = fn()
        times.append(time.perf_counter() - t0)
    return days, statistics.median(times)


def bench_world_episodes(n_episodes: int = 200, repeats: int = 5) -> BenchResult:
    world, scen, agent = load_world(), load_scenarios(), load_agent()
    fam = "combined"
    episodes = [make_episode(world, scen, fam, "moderate", s) for s in range(n_episodes)]

    def run() -> int:
        for ep in episodes:
            ctrl = RuleController(
                agent.rule_controller,
                public_repair_catalog(world),
                world.budget.initial_usd,
                world.repairs_max_concurrent,
            )
            run_episode(ep, ctrl)
        return n_episodes * world.episode_days

    days, t = _time(run, repeats)
    return BenchResult("world episodes (Variant A)", days, t)


def _candidate_plans() -> list[dict[int, list[Action]]]:
    plans: list[dict[int, list[Action]]] = [{} for _ in range(DECISION_PLANS)]
    for i, plan in enumerate(plans):
        actions: list[Action] = [SetRestriction(level=i % 4)]
        if i % 2:
            actions.append(StartRepair(project_id="pressure_mgmt"))
        if i % 3 == 0:
            actions.append(OrderImport(volume_ml=300.0, days=15))
        plan[0] = actions
    return plans


def bench_decision(repeats: int = 5) -> BenchResult:
    world, scen = load_world(), load_scenarios()
    ep = make_episode(world, scen, "combined", "moderate", 0)
    obs = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    horizon = world.planning_horizon_days
    plans = _candidate_plans()

    def run() -> int:
        fc = sample_forecast(ep.forecast_model, ep.seed, obs, 50.0, horizon, DECISION_SAMPLES)
        for plan in plans:
            for k in range(DECISION_SAMPLES):
                rollout(
                    obs, ep.planning_model, fc.inflow_ml[k], fc.demand_mult[k], plan, fc.failures[k]
                )
        return DECISION_PLANS * DECISION_SAMPLES * horizon

    days, t = _time(run, repeats)
    return BenchResult(f"decision (100 rollouts x {horizon} days)", days, t)


def main() -> int:
    print(f"python {sys.version.split()[0]}  numpy {np.__version__}  {platform.platform()}")
    results = [bench_world_episodes(), bench_decision()]
    ok = True
    for r in results:
        passed = r.days_per_s >= TARGET_DAYS_PER_S
        ok &= passed
        print(
            f"{r.name:<36} {r.sim_days:>7} sim-days  median {r.median_s * 1e3:8.1f} ms  "
            f"{r.days_per_s:>10,.0f} sim-days/s  {'PASS' if passed else 'FAIL'}"
        )
    print(f"target >= {TARGET_DAYS_PER_S:,.0f} sim-days/s per core")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
