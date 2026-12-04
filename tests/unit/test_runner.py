from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from simulation.actions import Action
from simulation.config import ScenariosConfig, WorldConfig, load_agent
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import make_episode, replan_reason, run_episode
from simulation.state import Observation, canonical_json
from tests.conftest import make_controller


class Idle:
    def __init__(self) -> None:
        self.seen: list[Observation] = []

    def decide(self, obs: Observation) -> Sequence[Action]:
        self.seen.append(obs)
        return ()


def test_episode_length_and_cadence(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "demand_surge", "none", 0)
    result = run_episode(ep, Idle())
    assert len(result.records) == 90
    assert [r.day for r in result.records] == list(range(90))
    cadence = [d.day for d in result.decisions if d.reason in ("start", "cadence")]
    assert cadence[:4] == [0, 7, 14, 21]


def test_pipe_failure_triggers_replan_next_day(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "none", 2)
    assert ep.exogenous.failure is not None
    result = run_episode(ep, Idle())
    fail_day = ep.exogenous.failure.day
    assert result.records[fail_day].failure_event
    assert any(d.day == fail_day + 1 and d.reason == "pipe_failure" for d in result.decisions)


def test_low_storage_triggers_on_downward_crossing(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    o = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    above = dataclasses.replace(o, day=10, storage_ml=0.26 * o.capacity_ml)
    below = dataclasses.replace(o, day=11, storage_ml=0.24 * o.capacity_ml)
    still = dataclasses.replace(o, day=12, storage_ml=0.20 * o.capacity_ml)
    assert replan_reason(below, above, 9, world_cfg) == "low_storage"
    assert replan_reason(still, below, 11, world_cfg) is None  # no repeat while below


def test_policies_receive_only_observations(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "combined", "severe", 1)
    policy = Idle()
    run_episode(ep, policy)
    assert policy.seen and all(isinstance(o, Observation) for o in policy.seen)


def test_seeded_episode_replays_byte_identically(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    agent = load_agent()
    runs: list[bytes] = []
    for _ in range(2):
        ep = make_episode(world_cfg, scenarios_cfg, "combined", "moderate", 42)
        res = run_episode(ep, make_controller(world_cfg, scenarios_cfg, agent, "combined"))
        runs.append(canonical_json((res.records, res.final_state, res.decisions)))
    assert runs[0] == runs[1]


def test_rollout_runs_on_planning_model(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "severe", 0)
    obs = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    r = rollout(obs, ep.planning_model, [38.0] * 30, [1.0] * 30)
    assert len(r.records) == 30
    assert r.records[0].leakage_frac == ep.planning_model.params.leakage_frac
    assert r.records[0].leakage_frac != ep.params.leakage_frac  # severe mismatch differs
