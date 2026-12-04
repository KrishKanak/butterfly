"""Variant A+: hold restriction 3, start the emergency repair when unlocked and affordable."""

from __future__ import annotations

import dataclasses

import pytest

from agents.baselines import StaticRulePolicy, make_a_plus
from simulation.actions import SetRestriction, StartRepair
from simulation.config import EMERGENCY_REPAIR_ID, AgentConfig, ScenariosConfig, WorldConfig
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import make_episode, run_episode
from simulation.state import Observation, PipeFailure, RepairObs

EMERGENCY = StartRepair(project_id=EMERGENCY_REPAIR_ID)


@pytest.fixture
def policy(agent_cfg: AgentConfig, world_cfg: WorldConfig) -> StaticRulePolicy:
    return make_a_plus(agent_cfg.static_rule, world_cfg)


@pytest.fixture
def obs(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Observation:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 0)
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


def _emergency(obs: Observation, status: str) -> Observation:
    repairs = tuple(
        RepairObs(r.id, status, r.start_day) if r.id == EMERGENCY_REPAIR_ID else r  # type: ignore[arg-type]
        for r in obs.repairs
    )
    return dataclasses.replace(obs, repairs=repairs, failure_active=status == "available")


def test_holds_level_three_and_nothing_else(policy: StaticRulePolicy, obs: Observation) -> None:
    assert policy.decide(obs) == [SetRestriction(level=3)]  # emergency repair still locked
    assert policy.decide(dataclasses.replace(obs, restriction=3)) == []


def test_starts_emergency_repair_when_unlocked(
    policy: StaticRulePolicy, obs: Observation, world_cfg: WorldConfig
) -> None:
    failed = _emergency(dataclasses.replace(obs, restriction=3), "available")
    assert policy.decide(failed) == [EMERGENCY]
    poor = dataclasses.replace(failed, budget_usd=world_cfg.emergency_repair.cost_usd - 1.0)
    assert policy.decide(poor) == []  # not affordable
    started = _emergency(dataclasses.replace(obs, restriction=3), "in_progress")
    assert policy.decide(started) == []


def test_respects_concurrency_cap(policy: StaticRulePolicy, obs: Observation) -> None:
    failed = _emergency(dataclasses.replace(obs, restriction=3), "available")
    busy = tuple(
        RepairObs(r.id, "in_progress", 0) if r.id != EMERGENCY_REPAIR_ID else r
        for r in failed.repairs
    )
    assert policy.decide(dataclasses.replace(failed, repairs=busy)) == []


def test_episode_repairs_real_failure(
    policy: StaticRulePolicy, world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 3)
    res = run_episode(ep, policy)
    assert all(r.restriction == 3 for r in res.records)
    started = [d for d in res.decisions if EMERGENCY in d.actions]
    assert len(started) == 1 and started[0].reason == "pipe_failure"
    assert started[0].outcomes == ("applied",)


def test_as_rollout_base_policy_repairs_sampled_failure(
    policy: StaticRulePolicy,
    obs: Observation,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 0)
    fail = PipeFailure(day=obs.day + 4, leakage_increase=0.12, q_max_factor=0.5)
    r = rollout(obs, ep.planning_model, [50.0] * 15, [1.0] * 15, None, fail, policy, world_cfg)
    assert r.handover_offset == 5
    assert EMERGENCY in r.base_decisions[0][1]


def test_default_rollout_base_policy_is_a_plus(agent_cfg: AgentConfig) -> None:
    assert agent_cfg.search.rollout_base_policy == "a_plus"
