"""Planner-side memory across an episode's decisions, and each decision's tool registry.

``DecisionMemory`` is the one place that turns "the planner is at a replan point" into a
``ToolRegistry``: it keeps the daily observations and the past decisions (with the world
gate's verdicts) that ``get_history`` reports, draws the decision's shared forecast
samples, and builds the ``DecisionContext``. The in-process planner (``agents/planner.py``)
and the MCP session (``mcp_server/session.py``) both use it, so a decision made over MCP
sees exactly the tools, samples, budget and history an in-process decision would.

It holds only planner-side data (observations, the planning and forecast models, public
config); nothing here can reach hidden world state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agents.baselines import make_a_plus
from agents.schemas import HistoryDecision
from agents.tools import VARIANT_TOOLS, DecisionContext, ToolRegistry
from counterfactual.evaluate import Objective
from simulation.config import (
    AgentConfig,
    LLMConfig,
    PlanLibraryConfig,
    SearchConfig,
    WorldConfig,
)
from simulation.forecast import Forecaster, ForecastModel
from simulation.mismatch import PlanningModel
from simulation.replan import Policy, ReplanRule
from simulation.state import Observation

Variant = Literal["B", "D"]
DecisionSource = Literal["llm", "fallback"]


@dataclass(frozen=True)
class RegistrySpec:
    """Everything fixed for an episode that a decision's registry is built from."""

    variant: Variant
    llm: LLMConfig
    search: SearchConfig
    library: PlanLibraryConfig
    objective: Objective
    planning_model: PlanningModel
    forecaster: Forecaster
    forecast_model: ForecastModel
    world: WorldConfig  # public config
    horizon_days: int
    base_policy: Policy | None
    replan: ReplanRule | None
    config_hash: str  # branch provenance only; never shown to the planner


def registry_spec(
    variant: Variant,
    agent: AgentConfig,
    world: WorldConfig,
    objective: Objective,
    planning_model: PlanningModel,
    forecaster: Forecaster,
    forecast_model: ForecastModel,
    config_hash: str,
) -> RegistrySpec:
    """The approved Phase 3a setup (SPEC.md v0.3.1 §8.2): C's rollout budget and samples,
    rollouts that hand over to base policy A+ after the first replan point. Used by both
    ``make_llm_planner`` and the MCP session."""
    return RegistrySpec(
        variant=variant,
        llm=agent.llm,
        search=agent.search,
        library=agent.plan_library,
        objective=objective,
        planning_model=planning_model,
        forecaster=forecaster,
        forecast_model=forecast_model,
        world=world,
        horizon_days=world.planning_horizon_days,
        base_policy=make_a_plus(agent.static_rule, world),
        replan=world,
        config_hash=config_hash,
    )


class DecisionMemory:
    """Daily observations and past decisions; builds one ``ToolRegistry`` per decision."""

    def __init__(self, spec: RegistrySpec) -> None:
        self.spec = spec
        self._history: list[Observation] = []
        self._past: list[HistoryDecision] = []

    @property
    def past(self) -> Sequence[HistoryDecision]:
        return tuple(self._past)

    def observe_day(self, obs: Observation) -> None:
        self._history.append(obs)

    def registry(self, obs: Observation) -> ToolRegistry:
        """The tool registry for a decision on ``obs`` (draws its shared forecast samples)."""
        s = self.spec
        horizon = min(s.horizon_days, s.world.episode_days - obs.day)
        forecast = s.forecaster.forecast(obs, horizon, s.search.forecast_samples)
        simulates = s.variant == "D"
        ctx = DecisionContext(
            obs=obs,
            history=tuple(o for o in self._history if o.day < obs.day),
            past_decisions=tuple(self._past),
            planning_model=s.planning_model,
            forecast_model=s.forecast_model,
            forecast=forecast,
            objective=s.objective,
            world=s.world,
            library=s.library,
            rollout_budget=s.search.rollout_budget if simulates else 0,
            n_samples_max=s.search.forecast_samples if simulates else 0,
            base_policy=s.base_policy,
            replan=s.replan,
            config_hash=s.config_hash,
            score_decimals=s.llm.compare_score_decimals,
            ml_decimals=s.llm.compare_ml_decimals,
        )
        return ToolRegistry(
            ctx,
            VARIANT_TOOLS[s.variant],
            s.llm.max_tool_calls_per_decision,
            require_simulated_commit=simulates,
        )

    def record_decision(self, day: int, plan_id: str | None, source: DecisionSource) -> None:
        """Remember a decision before the world gate has ruled on it."""
        self._past.append(
            HistoryDecision(
                day=day, plan_id=plan_id, source=source, gate_accepted=None, gate_reason=None
            )
        )

    def on_gate_verdict(self, day: int, accepted: bool, reason: str | None) -> None:
        """Attach the world gate's verdict to the decision made on ``day``."""
        if not self._past or self._past[-1].day != day:
            raise ValueError(f"no decision made on day {day}")
        update = {"gate_accepted": accepted, "gate_reason": reason}
        self._past[-1] = self._past[-1].model_copy(update=update)
