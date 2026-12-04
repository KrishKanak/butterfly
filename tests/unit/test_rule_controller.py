from __future__ import annotations

import dataclasses
import itertools

import pytest

from agents.baselines import RuleController
from simulation.actions import OrderImport, SetRestriction, StartRepair
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.observe import observe
from simulation.runner import make_episode, run_episode
from simulation.state import Observation
from tests.conftest import make_controller


@pytest.fixture
def ctrl(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> RuleController:
    return make_controller(world_cfg, scenarios_cfg, agent_cfg, "combined")


@pytest.fixture
def obs0(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Observation:
    ep = make_episode(world_cfg, scenarios_cfg, "combined", "none", 0)
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


@pytest.mark.parametrize(
    ("frac", "level"), [(0.9, 0), (0.6, 0), (0.59, 1), (0.39, 2), (0.24, 3), (0.0, 3)]
)
def test_threshold_levels(ctrl: RuleController, frac: float, level: int) -> None:
    assert ctrl.level_for(frac) == level


def test_hysteresis(ctrl: RuleController) -> None:
    assert ctrl.restriction_level(0.30, current=1) == 2  # tightens immediately
    assert ctrl.restriction_level(0.42, current=2) == 2  # within margin: hold
    assert ctrl.restriction_level(0.46, current=2) == 1  # cleared 0.40 + 0.05
    assert ctrl.restriction_level(0.70, current=3) == 0


def test_starts_best_value_repairs_when_affordable(ctrl: RuleController, obs0: Observation) -> None:
    actions = ctrl.decide(obs0)
    repairs = [a.project_id for a in actions if isinstance(a, StartRepair)]
    # value per $: pressure_mgmt 0.025/M, south_ring 0.0167/M, north_trunk 0.015/M; 2 concurrent
    assert repairs == ["pressure_mgmt", "south_ring"]
    assert SetRestriction(level=1) in actions  # storage starts at 50%: in [0.40, 0.60)


def test_no_repair_when_reserve_would_be_breached(ctrl: RuleController, obs0: Observation) -> None:
    poor = dataclasses.replace(obs0, budget_usd=2_500_000.0)  # reserve is $2.0M
    assert not [a for a in ctrl.decide(poor) if isinstance(a, StartRepair)]


def test_emergency_repair_first(ctrl: RuleController, obs0: Observation) -> None:
    repairs = tuple(
        dataclasses.replace(r, status="available") if r.id == "emergency_main" else r
        for r in obs0.repairs
    )
    obs = dataclasses.replace(obs0, repairs=repairs, failure_active=True)
    first = next(a for a in ctrl.decide(obs) if isinstance(a, StartRepair))
    assert first.project_id == "emergency_main"


@pytest.mark.parametrize("family", ["drought", "demand_surge", "pipe_failure", "combined"])
def test_actions_always_valid_and_only_at_replan_points(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    family: str,
) -> None:
    ctrl = make_controller(world_cfg, scenarios_cfg, agent_cfg, family)
    for seed in range(5):
        ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", seed)
        result = run_episode(ep, ctrl)
        for d in result.decisions:
            assert all(o == "applied" for o in d.outcomes), d
        days = result.records
        changes = {
            cur.day for prev, cur in itertools.pairwise(days) if cur.restriction != prev.restriction
        }
        assert changes <= {d.day for d in result.decisions}
        # Variant A never orders imports (SPEC.md §9.3)
        assert not any(isinstance(a, OrderImport) for d in result.decisions for a in d.actions)
