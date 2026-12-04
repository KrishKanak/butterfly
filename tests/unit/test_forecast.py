from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from simulation.config import ScenariosConfig, WorldConfig
from simulation.forecast import sample_forecast
from simulation.runner import make_episode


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
