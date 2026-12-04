from __future__ import annotations

import dataclasses
import inspect
import statistics
import typing

import pytest

from agents.search import (
    FixedPlanPolicy,
    NoChangePolicy,
    SearchPolicy,
    exhaustive,
    fixed_plan_library,
    halving_cost,
    plan_library,
    successive_halving,
)
from counterfactual.branches import BranchManager, Plan, RolloutBudget
from counterfactual.evaluate import Objective
from counterfactual.snapshots import take_snapshot
from simulation.actions import StartRepair
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig, load_experiments
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import Observation

OBJ_CFG = load_experiments().objective


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 1)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


def mgr_for(ep: Episode, obs: Observation, limit: int | None) -> BranchManager:
    fc = Forecaster(ep.forecast_model, ep.seed).forecast(obs, 30, 10)
    obj = Objective.from_config(ep.world_cfg, OBJ_CFG)
    return BranchManager(take_snapshot(obs), ep.planning_model, fc, obj, RolloutBudget(limit), "h")


def policy(
    ep: Episode, agent_cfg: AgentConfig, method: typing.Literal["halving", "exhaustive"]
) -> SearchPolicy:
    return SearchPolicy(
        method,
        ep.planning_model,
        Forecaster(ep.forecast_model, ep.seed),
        agent_cfg.search,
        agent_cfg.plan_library,
        Objective.from_config(ep.world_cfg, OBJ_CFG),
        30,
        90,
        ep.config_hash,
    )


def test_library_baseline_first_and_complete(agent_cfg: AgentConfig, obs: Observation) -> None:
    plans = plan_library(agent_cfg.plan_library, obs)
    assert plans[0] == Plan(restriction=obs.restriction)
    ids = [p.plan_id for p in plans]
    assert len(ids) == len(set(ids))
    # 4 levels x (none + 3 available repairs) x (none + 2 imports); emergency is locked
    assert len(plans) == 4 * 4 * 3


def test_exhaustive_picks_lowest_mean(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig
) -> None:
    mgr = mgr_for(ep, obs, None)
    plans = plan_library(agent_cfg.plan_library, obs)[:12]
    chosen, acc = exhaustive(mgr, plans)
    means = {pid: statistics.fmean(s) for pid, s in acc.items()}
    assert chosen.plan_id == min(means, key=lambda k: (means[k], k))
    assert mgr.budget.used == 12 * 10


@pytest.mark.parametrize("budget", [48, 60, 100, 150, 300])
def test_halving_respects_budget(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, budget: int
) -> None:
    mgr = mgr_for(ep, obs, budget)
    plans = plan_library(agent_cfg.plan_library, obs)
    chosen, acc = successive_halving(mgr, plans, eta=3)
    assert mgr.budget.used <= budget
    assert chosen.plan_id in acc
    assert all(len(s) >= 1 for s in acc.values()) and len(acc) == len(plans)  # all screened


def test_halving_with_ample_budget_matches_exhaustive(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig
) -> None:
    plans = plan_library(agent_cfg.plan_library, obs)
    best_star, _ = exhaustive(mgr_for(ep, obs, None), plans)
    best_c, acc = successive_halving(mgr_for(ep, obs, len(plans) * 10), plans, eta=3)
    assert all(len(s) == 10 for s in acc.values())
    assert best_c == best_star


def test_halving_rejects_more_plans_than_budget(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig
) -> None:
    with pytest.raises(ValueError):
        successive_halving(mgr_for(ep, obs, 10), plan_library(agent_cfg.plan_library, obs), 3)


def test_halving_cost_schedule() -> None:
    # 48 plans, s0=1: 48x1, 16 to 3 (+32), 6 to 9 (+36), 2 to 10 (+2) = 118
    assert halving_cost(48, 10, 1, 3) == 48 + 32 + 36 + 2
    assert halving_cost(1, 10, 1, 3) == 1
    assert halving_cost(5, 10, 10, 3) == 50


def test_policies_run_full_episode(ep: Episode, agent_cfg: AgentConfig) -> None:
    c, cstar = policy(ep, agent_cfg, "halving"), policy(ep, agent_cfg, "exhaustive")
    for pol in (c, cstar):
        result = run_episode(ep, pol)
        assert all(o == "applied" for d in result.decisions for o in d.outcomes)
        assert len(pol.reports) == len(result.decisions)
    for rep in c.reports:
        assert rep.rollouts_used <= agent_cfg.search.rollout_budget
    for rep in cstar.reports:
        assert rep.rollouts_used == rep.n_feasible * agent_cfg.search.forecast_samples
        baseline = rep.evaluations[0]
        assert baseline.plan_id.startswith("r") and baseline.n_samples == 10  # always simulated


def test_decides_near_episode_end(ep: Episode, agent_cfg: AgentConfig, obs: Observation) -> None:
    """Horizon is truncated to the days left (5 here) and a decision is still produced."""
    pol = policy(ep, agent_cfg, "halving")
    pol.decide(dataclasses.replace(obs, day=85))
    assert pol.reports[-1].day == 85 and pol.reports[-1].rollouts_used <= 100


def test_search_policy_cannot_receive_world_or_seed(ep: Episode) -> None:
    hints = typing.get_type_hints(SearchPolicy.__init__)
    params = inspect.signature(SearchPolicy.__init__).parameters
    assert "seed" not in params and "root_seed" not in params
    assert Episode not in hints.values()
    assert hints["forecaster"] is Forecaster
    public = [a for a in dir(Forecaster(ep.forecast_model, ep.seed)) if not a.startswith("_")]
    assert public == [
        "forecast",
        "inflow_mean_estimate",
    ]  # the root seed is not reachable through the public API


def test_no_change_policy_does_nothing(obs: Observation) -> None:
    assert NoChangePolicy().decide(obs) == ()


def test_fixed_plan_library_and_policy(agent_cfg: AgentConfig, obs: Observation) -> None:
    lib = agent_cfg.plan_library
    plans = fixed_plan_library(lib, ["pressure_mgmt", "emergency_main"])
    n = len(lib.restriction_levels) * 3 * (1 + len(lib.imports))
    assert len(plans) == n and len({p.plan_id for p in plans}) == n
    p = Plan(restriction=2, repair="pressure_mgmt")
    pol = FixedPlanPolicy(p)
    assert pol.decide(obs) == p.actions() == pol.decide(dataclasses.replace(obs, day=40))


def test_fixed_policy_requests_repair_only_while_available(ep: Episode) -> None:
    """The repair is started once; later decisions hold the restriction and pass the gate."""
    res = run_episode(ep, FixedPlanPolicy(Plan(restriction=1, repair="south_ring")))
    starts = [d for d in res.decisions if StartRepair(project_id="south_ring") in d.actions]
    assert len(starts) == 1
    assert all(o == "applied" for d in res.decisions for o in d.outcomes)
