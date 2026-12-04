from __future__ import annotations

import dataclasses

import pytest

from counterfactual.branches import BranchManager, BudgetExceededError, Plan, RolloutBudget
from counterfactual.evaluate import Terms, objective, terms_from_records
from counterfactual.snapshots import take_snapshot
from simulation.actions import OrderImport, SetRestriction, StartRepair
from simulation.config import ScenariosConfig, WorldConfig, load_experiments
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import Episode, make_episode
from simulation.state import Observation, canonical_json

SCALE = Terms(43.0, 45.0, 4.2e6, 1.0, 0.2)
WEIGHTS = load_experiments().objective.weights


def manager(ep: Episode, obs: Observation, limit: int | None = None) -> BranchManager:
    fc = Forecaster(ep.planning_model, ep.seed).forecast(obs, 30, 10)
    return BranchManager(
        take_snapshot(obs),
        ep.planning_model,
        fc,
        WEIGHTS,
        SCALE,
        ep.world_cfg.severe_shortage_storage_frac,
        RolloutBudget(limit),
        ep.config_hash,
    )


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "combined", "moderate", 3)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


def test_plan_actions_and_id() -> None:
    p = Plan(restriction=2, repair="south_ring", import_volume_ml=300.0, import_days=30)
    assert p.plan_id == "r2|south_ring|300ml/30d"
    assert p.actions() == [
        SetRestriction(level=2),
        StartRepair(project_id="south_ring"),
        OrderImport(volume_ml=300.0, days=30),
    ]
    assert Plan(restriction=0).plan_id == "r0|-|-"


def test_budget_charges_and_refuses() -> None:
    b = RolloutBudget(5)
    b.charge(3)
    assert b.remaining == 2
    with pytest.raises(BudgetExceededError):
        b.charge(3)
    assert b.used == 3
    unlimited = RolloutBudget(None)
    unlimited.charge(10_000)
    assert unlimited.remaining is None


def test_simulate_charges_budget_and_stops(ep: Episode, obs: Observation) -> None:
    mgr = manager(ep, obs, limit=12)
    mgr.simulate(Plan(restriction=0), range(10))
    with pytest.raises(BudgetExceededError):
        mgr.simulate(Plan(restriction=1), range(10))
    assert mgr.budget.used == 10 and len(mgr.branches) == 10


def test_common_random_numbers_across_plans(ep: Episode, obs: Observation) -> None:
    mgr = manager(ep, obs)
    a = mgr.simulate(Plan(restriction=0), range(10))
    b = mgr.simulate(Plan(restriction=3, repair="pressure_mgmt"), range(10))
    assert [x.forecast_sample_hash for x in a] == [x.forecast_sample_hash for x in b]
    assert len({x.forecast_sample_hash for x in a}) == 10  # samples differ from each other
    # a second decision on the same day redraws exactly the same samples
    again = manager(ep, obs).simulate(Plan(restriction=0), range(10))
    assert [x.score for x in again] == [x.score for x in a]


def test_branch_score_matches_manual_rollout(ep: Episode, obs: Observation) -> None:
    mgr = manager(ep, obs)
    plan = Plan(restriction=2, repair="south_ring")
    (branch,) = mgr.simulate(plan, [4])
    fc = Forecaster(ep.planning_model, ep.seed).forecast(obs, 30, 10)
    r = rollout(obs, ep.planning_model, fc.inflow_ml[4], fc.demand_mult[4], {0: plan.actions()})
    t = terms_from_records(r.records, r.final_state.spend_usd - obs.spend_usd, obs.capacity_ml, 0.1)
    assert branch.terms == t
    assert branch.score == objective(t, WEIGHTS, SCALE)
    assert branch.terms.spend_usd == 3_000_000.0


def test_branch_records_provenance(ep: Episode, obs: Observation) -> None:
    mgr = manager(ep, obs)
    (b,) = mgr.simulate(Plan(restriction=1), [0])
    assert b.parent_snapshot_id == mgr.snapshot.snapshot_id
    assert b.branch_id == f"{mgr.snapshot.snapshot_id}/r1|-|-/s0"
    assert b.config_hash == ep.config_hash and len(b.model_hash) == 16
    assert b.forecast_day == obs.day and b.violations == 0


def test_infeasible_plans_detected(ep: Episode, obs: Observation) -> None:
    poor = dataclasses.replace(obs, budget_usd=100_000.0)
    mgr = manager(ep, poor)
    assert mgr.infeasibility(Plan(restriction=1)) is None
    assert mgr.infeasibility(Plan(restriction=1, repair="north_trunk")) is not None
    assert mgr.infeasibility(Plan(restriction=0, repair="emergency_main")) is not None  # locked
    big = Plan(restriction=0, import_volume_ml=900.0, import_days=30)
    assert mgr.infeasibility(big) is not None


def test_branches_never_mutate_snapshot(ep: Episode, obs: Observation) -> None:
    mgr = manager(ep, obs)
    before = canonical_json(mgr.snapshot)
    mgr.simulate(
        Plan(restriction=3, repair="north_trunk", import_volume_ml=900.0, import_days=30), range(10)
    )
    assert canonical_json(mgr.snapshot) == before
    assert canonical_json(obs) == canonical_json(mgr.snapshot.obs)
