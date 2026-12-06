from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from simulation.actions import Action, StartRepair
from simulation.config import ScenariosConfig, WorldConfig, load_agent
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import (
    EpisodeStepper,
    low_storage_armed_next,
    make_episode,
    replan_reason,
    run_episode,
)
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
    cap = o.capacity_ml
    fracs = [0.26, 0.24, 0.20, 0.28, 0.23, 0.31, 0.24]  # day 10..16
    armed = True
    fired: list[int] = []
    for i, frac in enumerate(fracs):
        obs = dataclasses.replace(o, day=10 + i, storage_ml=frac * cap)
        if replan_reason(obs, 10 + i - 1, armed, world_cfg) == "low_storage":
            fired.append(10 + i)
        armed = low_storage_armed_next(armed, frac, world_cfg)
    # fires at the first crossing; recovery to 0.28 is inside the hysteresis band and does
    # not re-arm; recovery to 0.31 re-arms, so the next drop fires again
    assert fired == [11, 16]


def test_rearm_level_must_exceed_trigger(world_cfg: WorldConfig) -> None:
    with pytest.raises(ValidationError):
        WorldConfig.model_validate({**world_cfg.model_dump(), "replan_storage_rearm_frac": 0.2})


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


def test_stepper_driven_by_hand_matches_run_episode(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    """An external driver (the MCP session) gets exactly the world ``run_episode`` gives."""
    agent = load_agent()
    for family in ("pipe_failure", "combined"):
        ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", 3)
        ref = run_episode(ep, make_controller(world_cfg, scenarios_cfg, agent, family))
        ctrl = make_controller(world_cfg, scenarios_cfg, agent, family)
        stepper = EpisodeStepper(ep)
        while (point := stepper.next_decision()) is not None:
            assert stepper.pending == point
            assert stepper.observations[-1] == point.obs
            stepper.apply(ctrl.decide(point.obs))
        assert stepper.done
        res = stepper.result()
        assert canonical_json(
            (res.records, res.final_state, res.decisions, res.observations)
        ) == canonical_json((ref.records, ref.final_state, ref.decisions, ref.observations))


def test_stepper_rejected_decision_still_advances_the_day(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    """A gate rejection consumes the decision: the day runs with the state unchanged."""
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    stepper = EpisodeStepper(ep)
    point = stepper.next_decision()
    assert point is not None and point.day == 0
    verdict = stepper.apply([StartRepair(project_id="emergency_main")])  # locked: no failure yet
    assert not verdict.accepted
    nxt = stepper.next_decision()
    assert nxt is not None and nxt.day > point.day
    assert stepper.observations[1].day == 1


def test_stepper_guards_out_of_order_calls(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    stepper = EpisodeStepper(ep)
    with pytest.raises(RuntimeError, match="no decision"):
        stepper.apply(())
    with pytest.raises(RuntimeError, match="not finished"):
        stepper.result()
    stepper.next_decision()
    with pytest.raises(RuntimeError, match="still pending"):
        stepper.next_decision()


def test_rollout_runs_on_planning_model(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "severe", 0)
    obs = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    r = rollout(obs, ep.planning_model, [38.0] * 30, [1.0] * 30)
    assert len(r.records) == 30
    assert r.records[0].leakage_frac == ep.planning_model.params.leakage_frac
    assert r.records[0].leakage_frac != ep.params.leakage_frac  # severe mismatch differs
