from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from simulation.config import (
    AgentConfig,
    ScenariosConfig,
    WorldConfig,
    config_hash,
    load_agent,
    load_scenarios,
    load_world,
)
from simulation.state import WorldParams


def test_defaults_load(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    assert world_cfg.episode_days == 90
    assert world_cfg.planning_horizon_days == 90  # shrinking horizon: rest of episode
    assert world_cfg.replan_every_days == 7
    assert len(world_cfg.districts) == 4
    assert set(scenarios_cfg.families) == {"drought", "demand_surge", "pipe_failure", "combined"}
    assert set(scenarios_cfg.mismatch_levels) == {"none", "moderate", "severe"}
    assert world_cfg.imports.delivery_point == "reservoir"


def test_mismatch_levels_match_spec_table(scenarios_cfg: ScenariosConfig) -> None:
    m = scenarios_cfg.mismatch_levels
    assert (m["moderate"].leakage_error_frac, m["moderate"].elasticity_error_frac) == (0.2, 0.3)
    assert (m["moderate"].repair_delay_max_days, m["moderate"].forecast_bias_frac) == (5, 0.1)
    assert (m["severe"].leakage_error_frac, m["severe"].elasticity_error_frac) == (0.4, 0.6)
    assert (m["severe"].repair_delay_max_days, m["severe"].forecast_bias_frac) == (14, 0.25)


def test_per_capita_demand_converted_to_ml(world_cfg: WorldConfig) -> None:
    central = world_cfg.districts[0]
    assert central.essential_ml_per_day == pytest.approx(120_000 * 110 / 1e6)


def _world_dict(world_cfg: WorldConfig) -> dict[str, Any]:
    return world_cfg.model_dump()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("network", "leakage_frac"), 1.0),
        (("network", "leakage_frac"), 0.01),  # below leakage_min_frac
        (("reservoir", "capacity_ml"), -5.0),
        (("network", "q_max_ml_per_day"), 0.0),
        (("demand", "restriction_elasticity"), 1.5),
        (("imports", "delivery_point"), "pipeline"),
        (("budget", "initial_usd"), float("nan")),
    ],
)
def test_invalid_world_values_rejected(
    world_cfg: WorldConfig, path: tuple[str, str], value: object
) -> None:
    data = _world_dict(world_cfg)
    data[path[0]][path[1]] = value
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(data)


def test_unknown_keys_rejected(world_cfg: WorldConfig) -> None:
    data = _world_dict(world_cfg)
    data["reservoir"]["volume_ml"] = 1.0
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(data)


def test_duplicate_or_reserved_ids_rejected(world_cfg: WorldConfig) -> None:
    data = _world_dict(world_cfg)
    data["districts"][1]["id"] = data["districts"][0]["id"]
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(data)
    data = _world_dict(world_cfg)
    data["repairs"][0]["id"] = "emergency_main"
    with pytest.raises(ValidationError):
        WorldConfig.model_validate(data)


def test_ranges_must_be_ordered(scenarios_cfg: ScenariosConfig) -> None:
    data = scenarios_cfg.model_dump()
    data["families"]["demand_surge"]["demand_surge"]["multiplier"] = [1.5, 1.2]
    with pytest.raises(ValidationError):
        ScenariosConfig.model_validate(data)


def test_rule_thresholds_must_descend(agent_cfg: AgentConfig) -> None:
    data = agent_cfg.model_dump()
    data["rule_controller"]["level2_below_storage_frac"] = 0.7
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(data)


def test_config_hash_stable_and_sensitive(world_cfg: WorldConfig) -> None:
    assert config_hash(load_world(), load_scenarios()) == config_hash(
        load_world(), load_scenarios()
    )
    changed = world_cfg.model_copy(update={"episode_days": 91})
    assert config_hash(changed) != config_hash(world_cfg)
    assert load_agent().rule_controller.level1_below_storage_frac == 0.6


def test_family_can_override_import_delivery_point(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    fam = scenarios_cfg.families["drought"].model_copy(update={"import_delivery_point": "district"})
    params = WorldParams.from_config(world_cfg, fam)
    assert params.import_delivery_point == "district"
    assert params.import_max_ml_per_day == world_cfg.imports.district_max_ml_per_day
    default = WorldParams.from_config(world_cfg, scenarios_cfg.families["drought"])
    assert default.import_delivery_point == world_cfg.imports.delivery_point
    for name in ("pipe_failure", "combined"):  # retune_v1: tankers go straight to districts
        p = WorldParams.from_config(world_cfg, scenarios_cfg.families[name])
        assert p.import_delivery_point == "district"
