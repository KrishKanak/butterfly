"""The CI fault-injecting mock: forced fallback and single retry, reproducible on replay."""

from __future__ import annotations

from typing import Any

from agents.llm_clients import INJECTED_FAULT, FaultInjectingMock
from counterfactual.evaluate import Objective
from experiments.grid import EpisodeKey
from experiments.policies import make_policy
from experiments.run import FAULTS_ARM, MOCK_ARMS, mock_client
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig
from simulation.runner import make_episode, run_episode


def _run(
    variant: str,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> tuple[list[tuple[int, str | None, int]], str]:
    key = EpisodeKey(FAULTS_ARM, variant, "drought", "moderate", 1, 100)  # type: ignore[arg-type]
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 1)
    obj = Objective.from_config(world_cfg, experiments_cfg.objective)
    client = mock_client(FAULTS_ARM)
    pol = make_policy(key, ep, world_cfg, agent_cfg, obj, client)
    res = run_episode(ep, pol)
    planner: Any = pol  # the D/B planner keeps one record per decision
    records: list[tuple[int, str | None, int]] = [
        (r.day, r.fallback_reason, r.retries) for r in planner.records
    ]
    return records, repr(res.decisions)


def test_fault_arm_is_a_mock_arm() -> None:
    assert FAULTS_ARM in MOCK_ARMS
    assert isinstance(mock_client(FAULTS_ARM), FaultInjectingMock)


def test_faults_force_one_fallback_and_one_retry(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    mock = FaultInjectingMock()
    for variant in ("B", "D"):
        records, actions = _run(variant, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        by_day = {day: (reason, retries) for day, reason, retries in records}
        (fb_day,) = mock.fallback_days
        (retry_day,) = mock.retry_days
        reason, _ = by_day[fb_day]
        assert reason is not None and "invalid output" in reason
        assert by_day[retry_day] == (None, 1)
        others = [d for d in by_day if d not in (fb_day, retry_day)]
        assert all(by_day[d] == (None, 0) for d in others)
        # Stateless, so a second run (as a replay does) reproduces the episode exactly.
        again, actions2 = _run(variant, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        assert (again, actions2) == (records, actions)
    assert INJECTED_FAULT.startswith("not json")
