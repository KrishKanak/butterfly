"""The rollout recorder (Phase 5 exporter hook): off by default, context-local, and it never
changes what is simulated, scored or decided."""

from __future__ import annotations

import threading

import pytest

from agents.llm_clients import HeuristicMock
from counterfactual.branches import (
    BranchManager,
    Plan,
    RolloutBudget,
    RolloutTrace,
    record_rollouts,
)
from counterfactual.evaluate import Objective
from counterfactual.snapshots import take_snapshot
from experiments.grid import NO_ARM, EpisodeKey
from experiments.policies import make_policy
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import Observation, canonical_json


def _objective(ep: Episode, exp: ExperimentsConfig) -> Objective:
    return Objective.from_config(ep.world_cfg, exp.objective)


def _manager(ep: Episode, obs: Observation, exp: ExperimentsConfig) -> BranchManager:
    fc = Forecaster(ep.forecast_model, ep.seed).forecast(obs, 30, 10)
    return BranchManager(
        take_snapshot(obs), ep.planning_model, fc, _objective(ep, exp), RolloutBudget(None),
        ep.config_hash,
    )  # fmt: skip


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "combined", "moderate", 3)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


PLANS = (Plan(restriction=0), Plan(restriction=2, repair="south_ring"))


def test_recording_is_off_by_default_and_ends_with_the_context(
    ep: Episode, obs: Observation, experiments_cfg: ExperimentsConfig
) -> None:
    mgr = _manager(ep, obs, experiments_cfg)
    mgr.simulate(PLANS[0], range(3))  # nothing to record into: must just work
    with record_rollouts() as traces:
        mgr.simulate(PLANS[0], range(3))
    mgr.simulate(PLANS[1], range(3))
    assert len(traces) == 3
    assert [t.branch for t in traces] == mgr.branches[3:6]


def test_recorded_records_reproduce_the_branch_terms(
    ep: Episode, obs: Observation, experiments_cfg: ExperimentsConfig
) -> None:
    obj = _objective(ep, experiments_cfg)
    with record_rollouts() as traces:
        for plan in PLANS:
            _manager(ep, obs, experiments_cfg).simulate(plan, range(10))
    assert len(traces) == 20
    for t in traces:
        assert isinstance(t, RolloutTrace)
        assert len(t.records) == 30  # the 30-day forecast horizon used above
        spend = t.records[-1].spend_usd - obs.spend_usd
        assert obj.terms(t.records, spend) == t.branch.terms
        assert [r.day for r in t.records] == list(range(obs.day, obs.day + 30))


def test_recording_does_not_change_scores(
    ep: Episode, obs: Observation, experiments_cfg: ExperimentsConfig
) -> None:
    plain = [_manager(ep, obs, experiments_cfg).simulate(p, range(10)) for p in PLANS]
    with record_rollouts():
        recorded = [_manager(ep, obs, experiments_cfg).simulate(p, range(10)) for p in PLANS]
    assert recorded == plain


def test_nested_contexts_record_into_the_innermost_only(
    ep: Episode, obs: Observation, experiments_cfg: ExperimentsConfig
) -> None:
    mgr = _manager(ep, obs, experiments_cfg)
    with record_rollouts() as outer:
        mgr.simulate(PLANS[0], [0])
        with record_rollouts() as inner:
            mgr.simulate(PLANS[0], [1, 2])
        mgr.simulate(PLANS[0], [3])
    assert [t.branch.sample_index for t in outer] == [0, 3]
    assert [t.branch.sample_index for t in inner] == [1, 2]


def test_recording_does_not_leak_into_other_threads(
    ep: Episode, obs: Observation, experiments_cfg: ExperimentsConfig
) -> None:
    mgr = _manager(ep, obs, experiments_cfg)
    with record_rollouts() as traces:
        worker = threading.Thread(target=lambda: mgr.simulate(PLANS[0], range(4)))
        worker.start()
        worker.join()
    assert traces == [] and len(mgr.branches) == 4


@pytest.mark.parametrize("variant", ["C", "D"])
def test_whole_episodes_are_identical_with_recording(
    variant: str,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    """Same world records, decisions and planner records with and without the recorder."""
    arm = NO_ARM if variant == "C" else "mock"
    key = EpisodeKey(arm, variant, "drought", "moderate", 0, 100)  # type: ignore[arg-type]

    def run() -> tuple[bytes, int]:
        ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
        client = HeuristicMock() if variant == "D" else None
        pol = make_policy(key, ep, world_cfg, agent_cfg, _objective(ep, experiments_cfg), client)
        res = run_episode(ep, pol)
        planner = getattr(pol, "records", [])
        body = canonical_json(
            [res.records, res.decisions, [r.model_dump(mode="json") for r in planner]]
        )
        return body, len(res.decisions)

    plain, n = run()
    with record_rollouts() as traces:
        recorded, _ = run()
    assert recorded == plain
    assert n > 0 and len(traces) > 0
