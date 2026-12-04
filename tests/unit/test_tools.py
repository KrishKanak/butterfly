"""Tool registry: plan space, per-variant tool sets, rollout budget, parity with Variant C."""

from __future__ import annotations

import dataclasses
import math
import statistics

import pytest
from pydantic import BaseModel

from agents import schemas
from agents.baselines import make_a_plus
from agents.schemas import CommitResult, CompareResult, HistoryResult, SimulateResult, ToolError
from agents.search import fixed_plan_library, plan_library
from agents.tools import ToolRegistry, plan_from_id, plan_from_spec
from counterfactual.branches import BranchManager, Plan, RolloutBudget
from counterfactual.snapshots import take_snapshot
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.observe import observe
from simulation.runner import Episode, make_episode
from simulation.state import Observation
from tests.llm_helpers import first_obs, objective, plan, registry


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return first_obs(ep)


@pytest.fixture
def reg(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> ToolRegistry:
    return registry(ep, obs, agent_cfg, world_cfg)


def _sim(reg: ToolRegistry, spec: dict[str, object], n: int) -> BaseModel:
    return reg.call("simulate_plan", {"plan": spec, "n_samples": n})


# --------------------------------------------------------------------------- plan space


def test_plan_ids_round_trip_over_the_whole_library(
    obs: Observation, agent_cfg: AgentConfig
) -> None:
    lib = agent_cfg.plan_library
    plans = plan_library(lib, obs) + fixed_plan_library(lib, ["emergency_main"])
    for p in plans:
        assert plan_from_id(p.plan_id, lib) == p


@pytest.mark.parametrize("bad", ["r3|-", "x3|-|-", "r3|-|123ml/4d", "r03|-|-", "r9|-|-", ""])
def test_malformed_plan_ids_rejected(agent_cfg: AgentConfig, bad: str) -> None:
    with pytest.raises(ValueError):
        plan_from_id(bad, agent_cfg.plan_library)


def test_spec_outside_library_rejected(agent_cfg: AgentConfig) -> None:
    from agents.schemas import PlanSpec

    with pytest.raises(ValueError):
        plan_from_spec(PlanSpec(restriction=2, import_option=7), agent_cfg.plan_library)


# --------------------------------------------------------------------------- simulate


def test_simulate_matches_branch_manager_scores(
    reg: ToolRegistry, obs: Observation, ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """simulate_plan uses the same rollout, samples and base policy (A+) as Variant C."""
    out = _sim(reg, plan(3, "south_ring"), 10)
    assert isinstance(out, SimulateResult)
    mgr = BranchManager(
        take_snapshot(obs),
        ep.planning_model,
        reg.ctx.forecast,
        objective(world_cfg),
        RolloutBudget(None),
        ep.config_hash,
        make_a_plus(agent_cfg.static_rule, world_cfg),
        world_cfg,
    )
    ref = mgr.simulate(Plan(restriction=3, repair="south_ring"), range(10))
    assert out.mean_score == pytest.approx(statistics.fmean(b.score for b in ref), rel=1e-12)


def test_resampling_charges_only_new_samples(reg: ToolRegistry) -> None:
    charged: list[int] = []
    for n in (3, 7, 2):
        out = _sim(reg, plan(2), n)
        assert isinstance(out, SimulateResult)
        charged.append(out.rollouts_charged)
    assert charged == [3, 4, 0]
    assert reg.budget.used == 7


def test_budget_exhaustion_charges_nothing(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    reg = registry(ep, obs, agent_cfg, world_cfg, rollout_budget=12)
    assert isinstance(_sim(reg, plan(3), 10), SimulateResult)
    out = _sim(reg, plan(2), 5)
    assert isinstance(out, ToolError) and out.code == "budget_exhausted"
    assert reg.budget.used == 10 and reg.budget.remaining == 2
    assert reg.simulated("r2|-|-") == 0


@pytest.mark.parametrize(
    ("spec", "n", "code"),
    [
        (plan(2, "emergency_main"), 3, "invalid_plan"),  # locked at day 0
        (plan(2, None, 5), 3, "invalid_plan"),  # no such import option
        (plan(2), 11, "invalid_input"),  # more samples than exist
        (plan(2), 0, "invalid_input"),
    ],
)
def test_simulate_rejects_bad_requests(
    reg: ToolRegistry, spec: dict[str, object], n: int, code: str
) -> None:
    out = _sim(reg, spec, n)
    assert isinstance(out, ToolError) and out.code == code
    assert reg.budget.used == 0


def test_infeasible_plan_is_rejected_before_rollouts(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    poor = dataclasses.replace(obs, budget_usd=1_000_000.0)
    reg = registry(ep, poor, agent_cfg, world_cfg)
    out = _sim(reg, plan(3, "north_trunk"), 5)
    assert isinstance(out, ToolError) and "budget" in out.message
    assert reg.budget.used == 0


# --------------------------------------------------------------------------- compare


def _reference_scores(
    reg: ToolRegistry, ep: Episode, obs: Observation, agent: AgentConfig, world: WorldConfig
) -> dict[str, list[float]]:
    mgr = BranchManager(
        take_snapshot(obs),
        ep.planning_model,
        reg.ctx.forecast,
        objective(world),
        RolloutBudget(None),
        ep.config_hash,
        make_a_plus(agent.static_rule, world),
        world,
    )
    return {
        pid: [b.score for b in mgr.simulate(plan_from_id(pid, agent.plan_library), range(10))]
        for pid in ("r0|-|-", "r2|-|-", "r3|-|-")
    }


def test_compare_pairs_on_shared_samples_with_standard_errors(
    reg: ToolRegistry, ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _sim(reg, plan(0), 4)
    _sim(reg, plan(3), 10)
    _sim(reg, plan(2), 6)
    out = reg.call("compare_plans", {"plan_ids": ["r0|-|-", "r3|-|-", "r2|-|-"]})
    assert isinstance(out, CompareResult) and out.shared_samples == 4
    ref = {k: v[:4] for k, v in _reference_scores(reg, ep, obs, agent_cfg, world_cfg).items()}
    order = sorted(ref, key=lambda k: statistics.fmean(ref[k]))
    assert [r.plan_id for r in out.rows] == order
    best = ref[order[0]]
    tol = 10.0**-agent_cfg.llm.compare_score_decimals
    for row in out.rows:
        diffs = [a - b for a, b in zip(ref[row.plan_id], best, strict=True)]
        assert row.mean_shared == pytest.approx(statistics.fmean(ref[row.plan_id]), abs=tol)
        assert row.diff_vs_best == pytest.approx(statistics.fmean(diffs), abs=tol)
        if row.rank == 1:
            assert row.diff_vs_best == 0.0 and row.diff_se is None
        else:
            assert row.diff_vs_best >= 0
            expected_se = statistics.stdev(diffs) / math.sqrt(4)
            assert row.diff_se == pytest.approx(expected_se, abs=tol)
    r3 = next(r for r in out.rows if r.plan_id == "r3|-|-")
    assert r3.n == 10
    assert r3.mean_all == pytest.approx(
        statistics.fmean(_reference_scores(reg, ep, obs, agent_cfg, world_cfg)["r3|-|-"]), abs=tol
    )


def test_head_to_head_uses_all_samples_the_subset_shares(reg: ToolRegistry) -> None:
    """Ranking uses the samples shared by the plans being compared, not by every plan."""
    _sim(reg, plan(0), 3)
    _sim(reg, plan(3), 10)
    _sim(reg, plan(2), 10)
    everything = reg.call("compare_plans", {"plan_ids": ["r0|-|-", "r3|-|-", "r2|-|-"]})
    pair = reg.call("compare_plans", {"plan_ids": ["r3|-|-", "r2|-|-"]})
    assert isinstance(everything, CompareResult) and everything.shared_samples == 3
    assert isinstance(pair, CompareResult) and pair.shared_samples == 10
    assert {r.plan_id for r in pair.rows} == {"r3|-|-", "r2|-|-"}
    assert all(r.mean_shared == r.mean_all for r in pair.rows)


def test_compare_refuses_unsimulated_plans(reg: ToolRegistry) -> None:
    out = reg.call("compare_plans", {"plan_ids": ["r3|-|-"]})
    assert isinstance(out, ToolError) and out.code == "unknown_plan"


# --------------------------------------------------------------------------- commit


def test_d_commit_requires_simulation_except_baseline(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    reg = registry(ep, obs, agent_cfg, world_cfg)
    out = reg.call("propose_commit", {"plan_id": "r3|-|-", "rationale": "x"})
    assert isinstance(out, CommitResult) and not out.accepted
    ok = reg.call("propose_commit", {"plan_id": "r0|-|-", "rationale": "x"})
    assert isinstance(ok, CommitResult) and ok.accepted
    again = reg.call("propose_commit", {"plan_id": "r0|-|-", "rationale": "x"})
    assert isinstance(again, ToolError) and again.code == "already_committed"


def test_commit_rejects_infeasible_plan(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    reg = registry(ep, dataclasses.replace(obs, budget_usd=1e6), agent_cfg, world_cfg, "B")
    out = reg.call("propose_commit", {"plan_id": "r3|north_trunk|-", "rationale": "x"})
    assert isinstance(out, CommitResult) and not out.accepted and "budget" in (out.reason or "")
    assert reg.committed is None


# --------------------------------------------------------------------------- registry


def test_b_cannot_call_simulation_tools(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    reg = registry(ep, obs, agent_cfg, world_cfg, variant="B")
    sim = _sim(reg, plan(3), 5)
    cmp = reg.call("compare_plans", {"plan_ids": ["r3|-|-"]})
    assert isinstance(sim, ToolError) and sim.code == "not_allowed"
    assert isinstance(cmp, ToolError) and cmp.code == "not_allowed"
    assert reg.budget.used == 0
    ok = reg.call("propose_commit", {"plan_id": "r3|-|-", "rationale": "x"})
    assert isinstance(ok, CommitResult) and ok.accepted  # B commits without simulating


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("launch", {}, "unknown_tool"),
        ("get_history", {"days": -1}, "invalid_input"),
        ("observe_world", {"peek": True}, "invalid_input"),
        ("simulate_plan", {"plan": "r3"}, "invalid_input"),
        ("compare_plans", {"plan_ids": []}, "invalid_input"),
    ],
)
def test_bad_calls_return_errors_without_raising(
    reg: ToolRegistry, name: str, args: dict[str, object], code: str
) -> None:
    out = reg.call(name, args)
    assert isinstance(out, ToolError) and out.code == code
    assert reg.calls[-1].ok is False and reg.calls[-1].error_code == code


def test_call_limit(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    reg = registry(ep, obs, agent_cfg, world_cfg, max_calls=2)
    reg.call("observe_world")
    reg.call("list_actions")
    out = reg.call("get_forecast")
    assert isinstance(out, ToolError) and out.code == "call_limit"


def test_history_holds_only_past_days(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    from simulation.engine import step

    state, prev = ep.initial_state, None
    seen: list[Observation] = []
    for day in range(10):
        seen.append(observe(state, ep.params.capacity_ml, prev, ep.noise))
        state, prev = step(
            state, ep.params, ep.exogenous.inflow_ml[day], ep.exogenous.demand_mult[day], None
        )
    today = observe(state, ep.params.capacity_ml, prev, ep.noise)
    reg = registry(ep, today, agent_cfg, world_cfg)
    reg.ctx = dataclasses.replace(reg.ctx, history=tuple(seen))
    out = reg.call("get_history", {"days": 3})
    assert isinstance(out, HistoryResult)
    assert [d.day for d in out.days] == [7, 8, 9]


# --------------------------------------------------------------------------- units


def _output_models() -> list[type[BaseModel]]:
    names = [
        "ObservationView",
        "RepairView",
        "PendingImportView",
        "ForecastWeek",
        "ForecastView",
        "RepairOption",
        "ImportOptionView",
        "ActionsView",
        "SimulateResult",
        "CompareRow",
        "HistoryDay",
    ]
    return [getattr(schemas, n) for n in names]


@pytest.mark.parametrize("model", _output_models(), ids=lambda m: m.__name__)
def test_tool_outputs_carry_units(model: type[BaseModel]) -> None:
    """Fields named in ML, $ or days say so in their description, for the LLM's benefit."""
    for name, f in model.model_fields.items():
        desc = f.description or ""
        if name.endswith(("_ml", "_ml_per_day")):
            assert "ML" in desc, (model.__name__, name)
        if name.endswith("_usd"):
            assert "$" in desc, (model.__name__, name)
        if name.endswith(("_days", "_day")) or name in ("days", "day"):
            assert "day" in desc, (model.__name__, name)
