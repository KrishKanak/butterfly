from __future__ import annotations

import pytest
from hypothesis import HealthCheck, settings

from agents.baselines import RuleController, public_repair_catalog
from simulation.config import (
    AgentConfig,
    ExperimentsConfig,
    ScenariosConfig,
    WorldConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)

settings.register_profile(
    "default", max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("ci", max_examples=500, deadline=None)
settings.load_profile("default")


@pytest.fixture(scope="session")
def world_cfg() -> WorldConfig:
    return load_world()


@pytest.fixture(scope="session")
def scenarios_cfg() -> ScenariosConfig:
    return load_scenarios()


@pytest.fixture(scope="session")
def agent_cfg() -> AgentConfig:
    return load_agent()


@pytest.fixture(scope="session")
def experiments_cfg() -> ExperimentsConfig:
    return load_experiments()


def make_controller(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig, family: str
) -> RuleController:
    return RuleController(
        agent_cfg.rule_controller,
        public_repair_catalog(world_cfg),
        world_cfg.budget.initial_usd,
        world_cfg.repairs_max_concurrent,
    )
