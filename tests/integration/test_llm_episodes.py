"""Whole episodes: B and D with the heuristic mock, and the gate's regression guarantee."""

from __future__ import annotations

import pytest

from agents.baselines import RuleController, make_a_plus, public_repair_catalog
from agents.llm_clients import HeuristicMock
from agents.search import SearchPolicy
from simulation.actions import Applied, apply_action
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.engine import step
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.replan import Policy, low_storage_armed_next, replan_reason
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import StepRecord
from tests.llm_helpers import objective, planner

FAMILIES = ("drought", "demand_surge", "pipe_failure", "combined")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("variant", ["B", "D"])
def test_mock_episode_completes_within_limits(
    family: str,
    variant: str,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", 2)
    pol = planner(ep, variant, HeuristicMock(), agent_cfg, world_cfg)
    res = run_episode(ep, pol)
    assert len(res.records) == world_cfg.episode_days
    assert len(pol.records) == len(res.decisions)
    for rec in pol.records:
        assert rec.source == "llm"  # the heuristic mock always answers validly
        assert rec.rollouts_used <= rec.rollout_budget
        assert len(rec.llm_calls) <= agent_cfg.llm.max_llm_calls_per_decision
        assert (rec.rollouts_used == 0) == (variant == "B")
        assert rec.gate_accepted is True and rec.gate_reason is None
    assert all(o == "applied" for d in res.decisions for o in d.outcomes)
    cap = ep.params.capacity_ml
    assert all(o.budget_usd >= 0 for o in res.observations)
    assert all(-1e-9 <= r.storage_end_ml <= cap + 1e-9 for r in res.records)


def _per_action_reference(ep: Episode, policy: Policy) -> tuple[StepRecord, ...]:
    """The Phase 1-2 world loop: apply actions one by one, skipping rejected ones."""
    state, prev, last, armed = ep.initial_state, None, None, True
    out: list[StepRecord] = []
    for day in range(ep.world_cfg.episode_days):
        obs = observe(state, ep.params.capacity_ml, prev, ep.noise)
        reason = replan_reason(obs, last, armed, ep.world_cfg)
        armed = low_storage_armed_next(armed, obs.storage_frac, ep.world_cfg)
        if reason is not None:
            last = day
            for action in policy.decide(obs):
                result = apply_action(state, action, ep.params)
                assert isinstance(result, Applied), "reference only valid without rejections"
                state = result.state
        exo = ep.exogenous
        state, prev = step(state, ep.params, exo.inflow_ml[day], exo.demand_mult[day], exo.failure)
        out.append(prev)
    return tuple(out)


@pytest.mark.parametrize("family", FAMILIES)
def test_gate_reproduces_the_per_action_world_loop(
    family: str,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    """Routing every decision through the atomic gate leaves A, A+ and C results unchanged."""
    ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", 1)

    def policies() -> dict[str, Policy]:
        return {
            "A": RuleController(
                agent_cfg.rule_controller,
                public_repair_catalog(world_cfg),
                world_cfg.budget.initial_usd,
                world_cfg.repairs_max_concurrent,
            ),
            "A+": make_a_plus(agent_cfg.static_rule, world_cfg),
            "C": SearchPolicy(
                "halving",
                ep.planning_model,
                Forecaster(ep.forecast_model, ep.seed),
                agent_cfg.search,
                agent_cfg.plan_library,
                objective(world_cfg),
                world_cfg.planning_horizon_days,
                world_cfg.episode_days,
                ep.config_hash,
                make_a_plus(agent_cfg.static_rule, world_cfg),
                world_cfg,
            ),
        }

    for name, policy in policies().items():
        gated = run_episode(ep, policy).records
        reference = _per_action_reference(ep, policies()[name])
        assert gated == reference, name
