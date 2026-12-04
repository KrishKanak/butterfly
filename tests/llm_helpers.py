"""Shared builders for Phase 3a planner/tool tests (mock LLM only, never a network)."""

from __future__ import annotations

import json
from typing import Any

from agents.baselines import make_a_plus
from agents.llm_clients import LLMClient
from agents.planner import LLMPlannerPolicy, make_llm_planner
from agents.tools import VARIANT_TOOLS, DecisionContext, ToolRegistry
from counterfactual.evaluate import Objective
from simulation.config import AgentConfig, WorldConfig, load_experiments
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.runner import Episode
from simulation.state import Observation


def objective(world: WorldConfig) -> Objective:
    return Objective.from_config(world, load_experiments().objective)


def first_obs(ep: Episode) -> Observation:
    return observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)


def planner(
    ep: Episode, variant: str, client: LLMClient, agent: AgentConfig, world: WorldConfig
) -> LLMPlannerPolicy:
    assert variant in ("B", "D")
    return make_llm_planner(
        variant,  # type: ignore[arg-type]
        client,
        agent,
        world,
        objective(world),
        ep.planning_model,
        Forecaster(ep.forecast_model, ep.seed),
        ep.forecast_model,
        ep.config_hash,
    )


def registry(
    ep: Episode,
    obs: Observation,
    agent: AgentConfig,
    world: WorldConfig,
    variant: str = "D",
    rollout_budget: int | None = None,
    max_calls: int = 100,
) -> ToolRegistry:
    n = agent.search.forecast_samples
    forecast = Forecaster(ep.forecast_model, ep.seed).forecast(
        obs, min(world.planning_horizon_days, world.episode_days - obs.day), n
    )
    ctx = DecisionContext(
        obs=obs,
        history=(),
        past_decisions=(),
        planning_model=ep.planning_model,
        forecast_model=ep.forecast_model,
        forecast=forecast,
        objective=objective(world),
        world=world,
        library=agent.plan_library,
        rollout_budget=agent.search.rollout_budget if rollout_budget is None else rollout_budget,
        n_samples_max=n,
        base_policy=make_a_plus(agent.static_rule, world),
        replan=world,
        config_hash=ep.config_hash,
        score_decimals=agent.llm.compare_score_decimals,
        ml_decimals=agent.llm.compare_ml_decimals,
    )
    return ToolRegistry(ctx, VARIANT_TOOLS[variant], max_calls, variant == "D")


def plan(
    restriction: int, repair: str | None = None, option: int | None = None, n: int | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"restriction": restriction, "repair": repair, "import_option": option}
    if n is not None:
        out["n_samples"] = n
    return out


def propose(*plans: dict[str, Any]) -> str:
    return json.dumps({"plans": list(plans), "rationale": "test"})


def commit(plan_id: str) -> str:
    return json.dumps({"action": "commit", "plan_id": plan_id, "rationale": "test"})


def revise(*plans: dict[str, Any]) -> str:
    return json.dumps({"action": "revise", "plans": list(plans), "rationale": "test"})


def final(plan_id: str) -> str:
    return json.dumps({"plan_id": plan_id, "rationale": "test"})


def b_commit(restriction: int, repair: str | None = None, option: int | None = None) -> str:
    return json.dumps({"plan": plan(restriction, repair, option), "rationale": "test"})
