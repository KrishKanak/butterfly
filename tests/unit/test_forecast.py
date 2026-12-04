from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from simulation.config import ScenariosConfig, WorldConfig
from simulation.engine import step
from simulation.forecast import observed_demand_index, sample_forecast
from simulation.observe import observe
from simulation.runner import Episode, make_episode
from simulation.state import Observation


def test_shapes_and_reproducibility(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 4)
    a = sample_forecast(ep.planning_model, ep.seed, 7, 30.0, 30, 10)
    b = sample_forecast(ep.planning_model, ep.seed, 7, 30.0, 30, 10)
    assert a == b
    assert len(a.inflow_ml) == 10 and all(len(s) == 30 for s in a.inflow_ml)
    assert a != sample_forecast(ep.planning_model, ep.seed, 14, 30.0, 30, 10)


def test_bias_scales_inflow(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 1)
    unbiased = sample_forecast(ep.planning_model, 1, 0, None, 30, 50)
    biased_model = dataclasses.replace(ep.planning_model, forecast_bias=0.25)
    biased = sample_forecast(biased_model, 1, 0, None, 30, 50)
    ratio = np.array(biased.inflow_ml) / np.array(unbiased.inflow_ml)
    np.testing.assert_allclose(ratio, 1.25)


def test_conditioning_on_observed_inflow(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 1)
    mu = ep.planning_model.inflow_mean_ml_per_day
    low = sample_forecast(ep.planning_model, 1, 5, mu * 0.3, 30, 400)
    high = sample_forecast(ep.planning_model, 1, 5, mu * 3.0, 30, 400)
    day1_low = float(np.mean([s[0] for s in low.inflow_ml]))
    day1_high = float(np.mean([s[0] for s in high.inflow_ml]))
    assert day1_low < mu < day1_high
    # persistence decays toward climatology by the end of the horizon
    end_high = float(np.mean([s[-1] for s in high.inflow_ml]))
    assert end_high == pytest.approx(mu, rel=0.25)


def _observations(ep: Episode) -> list[Observation]:
    """Observation at the start of every day under an idle policy."""
    state, prev = ep.initial_state, None
    out: list[Observation] = []
    for day in range(ep.world_cfg.episode_days):
        out.append(observe(state, ep.params.capacity_ml, prev, ep.noise))
        state, prev = step(
            state, ep.params, ep.exogenous.inflow_ml[day], ep.exogenous.demand_mult[day]
        )
    return out


def test_demand_index_near_one_without_shock(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    obs = _observations(ep)
    idx = [observed_demand_index(o, ep.planning_model) for o in obs[1:20]]
    assert observed_demand_index(obs[0], ep.planning_model) is None
    assert all(i is not None and 0.75 < i < 1.25 for i in idx)


def test_forecast_during_surge_has_higher_demand_mean(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    for seed in range(5):
        ep = make_episode(world_cfg, scenarios_cfg, "demand_surge", "none", seed)
        surge = ep.exogenous.surge
        assert surge is not None
        obs = _observations(ep)
        before, during = obs[surge.start_day - 1], obs[surge.start_day + 3]
        week: list[float] = []
        next_day: list[float] = []
        for o in (before, during):
            idx = observed_demand_index(o, ep.planning_model)
            fc = sample_forecast(
                ep.planning_model, ep.seed, o.day, o.prev_inflow_obs_ml, 30, 10, idx
            )
            week.append(float(np.mean([s[:7] for s in fc.demand_mult])))
            next_day.append(float(np.mean([s[0] for s in fc.demand_mult])))
        assert week[1] > week[0], (seed, week)
        # the signal is strongest one day ahead and decays at the demand process's phi
        assert next_day[1] > next_day[0] + 0.05, (seed, next_day)
