"""Rollout-algorithm form: candidate plan for the first interval, then a base policy."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from simulation.actions import Action, SetRestriction, StartRepair
from simulation.config import EMERGENCY_REPAIR_ID, AgentConfig, ScenariosConfig, WorldConfig
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import Episode, make_episode
from simulation.state import Observation, PipeFailure
from tests.conftest import make_controller

DAYS = 20
INFLOW = [50.0] * DAYS
DEMAND = [1.0] * DAYS


class Recorder:
    """Base policy that records what it saw and does nothing."""

    def __init__(self) -> None:
        self.seen: list[Observation] = []

    def decide(self, obs: Observation) -> Sequence[Action]:
        self.seen.append(obs)
        return ()


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 2)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


def test_sampled_failure_triggers_emergency_repair_via_base_policy(
    ep: Episode,
    obs: Observation,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    fail = PipeFailure(day=obs.day + 2, leakage_increase=0.12, q_max_factor=0.5)
    base = make_controller(world_cfg, scenarios_cfg, agent_cfg, "drought")
    r = rollout(obs, ep.planning_model, INFLOW, DEMAND, None, fail, base, world_cfg)
    # failure on offset 2 -> the base policy replans at offset 3 and starts the repair
    assert r.handover_offset == 3
    k, actions = r.base_decisions[0]
    assert k == 3 and StartRepair(project_id=EMERGENCY_REPAIR_ID) in actions
    em = next(x for x in r.final_state.repairs if x.id == EMERGENCY_REPAIR_ID)
    assert em.status in {"in_progress", "done"}
    # held open-loop, nothing reacts and the failed main is never repaired
    held = rollout(obs, ep.planning_model, INFLOW, DEMAND, None, fail)
    em_held = next(x for x in held.final_state.repairs if x.id == EMERGENCY_REPAIR_ID)
    assert em_held.status == "available" and held.base_decisions == ()
    assert held.final_state.failure_day is not None


def test_candidate_actions_only_in_first_interval(
    ep: Episode, obs: Observation, world_cfg: WorldConfig
) -> None:
    plan = {0: [SetRestriction(level=3)], 10: [SetRestriction(level=0)]}
    rec = Recorder()
    r = rollout(obs, ep.planning_model, INFLOW, DEMAND, plan, None, rec, world_cfg)
    every = world_cfg.replan_every_days
    assert r.handover_offset == every
    assert [k for k, _ in r.base_decisions] == [every, 2 * every]
    assert [o.day for o in rec.seen] == [obs.day + every, obs.day + 2 * every]
    # the offset-10 candidate action was dropped: restriction 3 persists (recorder does nothing)
    assert all(x.restriction == 3 for x in r.records)
    # without a base policy the schedule is followed as given
    held = rollout(obs, ep.planning_model, INFLOW, DEMAND, plan)
    assert held.records[9].restriction == 3 and held.records[10].restriction == 0
    assert held.handover_offset is None


def test_base_policy_sees_only_simulated_observations(
    ep: Episode, obs: Observation, world_cfg: WorldConfig
) -> None:
    rec = Recorder()
    r = rollout(obs, ep.planning_model, INFLOW, DEMAND, None, None, rec, world_cfg)
    for o in rec.seen:
        k = o.day - obs.day
        # exact readings of the rollout's own trajectory, not the world's
        assert o.storage_ml == r.records[k - 1].storage_end_ml
        assert o.prev_inflow_obs_ml == INFLOW[k - 1]


def test_base_policy_requires_replan_rule(ep: Episode, obs: Observation) -> None:
    with pytest.raises(ValueError):
        rollout(obs, ep.planning_model, INFLOW, DEMAND, None, None, Recorder(), None)
