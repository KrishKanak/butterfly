"""The policy of each variant for one episode (SPEC §9.3), built only from public inputs."""

from __future__ import annotations

from collections.abc import Callable

from agents.baselines import RuleController, make_a_plus, public_repair_catalog
from agents.llm_clients import LLMClient
from agents.planner import make_llm_planner
from agents.search import SearchPolicy, fixed_plan_library
from counterfactual.evaluate import Objective
from experiments.grid import EpisodeKey
from simulation.config import EMERGENCY_REPAIR_ID, AgentConfig, WorldConfig
from simulation.forecast import Forecaster
from simulation.replan import Policy
from simulation.runner import Episode


def with_budget(agent: AgentConfig, rollout_budget: int) -> AgentConfig:
    """The agent config with C's and D's rollout budget per decision set (budget sweep)."""
    search = agent.search.model_copy(update={"rollout_budget": rollout_budget})
    return agent.model_copy(update={"search": search})


def c_min_budget(world: WorldConfig, agent: AgentConfig) -> int:
    """The smallest budget at which C runs in every state: successive halving gives every
    feasible plan at least one rollout, and up to the whole plan library can be feasible."""
    repairs = [*(r.id for r in world.repairs), EMERGENCY_REPAIR_ID]
    return len(fixed_plan_library(agent.plan_library, repairs))


def rule_controller(world: WorldConfig, agent: AgentConfig) -> RuleController:
    return RuleController(
        agent.rule_controller,
        public_repair_catalog(world),
        world.budget.initial_usd,
        world.repairs_max_concurrent,
    )


def base_policy(world: WorldConfig, agent: AgentConfig) -> Policy | None:
    """The rollout base policy configured for search (A+ by default, SPEC §7)."""
    name = agent.search.rollout_base_policy
    if name == "a_plus":
        return make_a_plus(agent.static_rule, world)
    if name == "rule_controller":
        return rule_controller(world, agent)
    return None


def make_policy(
    key: EpisodeKey,
    ep: Episode,
    world: WorldConfig,
    agent: AgentConfig,
    objective: Objective,
    client: LLMClient | None = None,
    expired: Callable[[], bool] | None = None,
) -> Policy:
    """``agent`` is the arm's config (model selected); the key's budget is applied here.
    ``client`` is required for B and D; ``expired`` is their episode time limit."""
    agent = with_budget(agent, key.rollout_budget)
    v = key.variant
    if v == "A":
        return rule_controller(world, agent)
    if v == "A+":
        return make_a_plus(agent.static_rule, world)
    if v in ("C", "C*"):
        hold = agent.search.rollout_base_policy == "hold_plan"
        return SearchPolicy(
            "halving" if v == "C" else "exhaustive",
            ep.planning_model,
            Forecaster(ep.forecast_model, ep.seed),
            agent.search,
            agent.plan_library,
            objective,
            world.planning_horizon_days,
            world.episode_days,
            ep.config_hash,
            base_policy(world, agent),
            None if hold else world,
        )
    if client is None:
        raise ValueError(f"variant {v} needs an LLM client")
    return make_llm_planner(
        v,
        client,
        agent,
        world,
        objective,
        ep.planning_model,
        Forecaster(ep.forecast_model, ep.seed),
        ep.forecast_model,
        ep.config_hash,
        expired=expired,
    )
