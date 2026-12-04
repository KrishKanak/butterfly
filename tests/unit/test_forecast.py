from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from simulation.config import ScenariosConfig, WorldConfig
from simulation.engine import step
from simulation.forecast import (
    Forecast,
    Forecaster,
    ForecastModel,
    observed_demand_index,
    sample_forecast,
)
from simulation.observe import observe
from simulation.runner import Episode, make_episode
from simulation.state import Observation


def no_hazards(model: ForecastModel) -> ForecastModel:
    h = model.hazards.model_copy(
        update={"pipe_failure_daily_prob": 0.0, "surge_onset_daily_prob": 0.0}
    )
    return dataclasses.replace(model, hazards=h)


def _observations(ep: Episode) -> list[Observation]:
    """Observation at the start of every day under an idle policy."""
    state, prev = ep.initial_state, None
    out: list[Observation] = []
    for day in range(ep.world_cfg.episode_days):
        out.append(observe(state, ep.params.capacity_ml, prev, ep.noise))
        state, prev = step(
            state,
            ep.params,
            ep.exogenous.inflow_ml[day],
            ep.exogenous.demand_mult[day],
            ep.exogenous.failure,
        )
    return out


@pytest.fixture
def drought(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 4)


def test_shapes_and_reproducibility(drought: Episode) -> None:
    obs = _observations(drought)
    a = sample_forecast(drought.forecast_model, drought.seed, obs[7], 50.0, 30, 10)
    assert a == sample_forecast(drought.forecast_model, drought.seed, obs[7], 50.0, 30, 10)
    assert len(a.inflow_ml) == 10 and all(len(s) == 30 for s in a.inflow_ml)
    assert len(a.demand_mult) == 10 and len(a.failures) == 10
    assert a != sample_forecast(drought.forecast_model, drought.seed, obs[14], 50.0, 30, 10)


def test_bias_scales_inflow(drought: Episode) -> None:
    obs = _observations(drought)[0]
    unbiased = dataclasses.replace(drought.forecast_model, forecast_bias=0.0)
    biased = dataclasses.replace(drought.forecast_model, forecast_bias=0.25)
    a = sample_forecast(unbiased, 1, obs, 50.0, 30, 50)
    b = sample_forecast(biased, 1, obs, 50.0, 30, 50)
    np.testing.assert_allclose(np.array(b.inflow_ml) / np.array(a.inflow_ml), 1.25)


def test_conditioning_on_observed_inflow(drought: Episode) -> None:
    obs = _observations(drought)[5]
    mu = 50.0
    low_obs = dataclasses.replace(obs, prev_inflow_obs_ml=mu * 0.3)
    high_obs = dataclasses.replace(obs, prev_inflow_obs_ml=mu * 3.0)
    model = dataclasses.replace(drought.forecast_model, forecast_bias=0.0)
    low = sample_forecast(model, 1, low_obs, mu, 30, 400)
    high = sample_forecast(model, 1, high_obs, mu, 30, 400)
    day1_low = float(np.mean([s[0] for s in low.inflow_ml]))
    day1_high = float(np.mean([s[0] for s in high.inflow_ml]))
    assert day1_low < mu < day1_high
    # persistence decays toward the mean by the end of the horizon
    assert float(np.mean([s[-1] for s in high.inflow_ml])) == pytest.approx(mu, rel=0.25)


def test_inflow_mean_estimate_shrinks_to_prior(drought: Episode) -> None:
    m = drought.forecast_model
    fc = Forecaster(m, drought.seed)
    assert fc.inflow_mean_estimate() == m.inflow_prior_mean_ml_per_day
    obs = _observations(drought)
    for o in obs[1:31]:
        fc.forecast(o, 5, 1)
    observed = [o.prev_inflow_obs_ml for o in obs[1:31] if o.prev_inflow_obs_ml is not None]
    w = m.inflow_prior_weight_days
    expected = (w * m.inflow_prior_mean_ml_per_day + math.fsum(observed)) / (w + len(observed))
    assert fc.inflow_mean_estimate() == pytest.approx(expected)


def test_demand_index_near_one_without_shock(drought: Episode) -> None:
    obs = _observations(drought)
    idx = [observed_demand_index(o, drought.forecast_model) for o in obs[1:20]]
    assert observed_demand_index(obs[0], drought.forecast_model) is None
    assert all(i is not None and 0.75 < i < 1.25 for i in idx)


def test_demand_anomaly_decays_at_configured_rate(drought: Episode) -> None:
    obs = _observations(drought)[10]
    model = dataclasses.replace(no_hazards(drought.forecast_model), demand_sigma=0.0)
    idx = observed_demand_index(obs, model)
    assert idx is not None
    fc = sample_forecast(model, 0, obs, 50.0, 30, 2)
    expected = [idx ** (model.demand_anomaly_decay**k) for k in range(1, 31)]
    np.testing.assert_allclose(fc.demand_mult[0], expected, rtol=1e-12)


def test_forecast_during_surge_has_higher_demand_mean(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    for seed in range(5):
        ep = make_episode(world_cfg, scenarios_cfg, "demand_surge", "none", seed)
        surge = ep.exogenous.surge
        assert surge is not None
        model = no_hazards(ep.forecast_model)
        obs = _observations(ep)
        before, during = obs[surge.start_day - 1], obs[surge.start_day + 3]
        week: list[float] = []
        month: list[float] = []
        for o in (before, during):
            fc = sample_forecast(model, ep.seed, o, 50.0, 30, 10)
            week.append(float(np.mean([s[:7] for s in fc.demand_mult])))
            month.append(float(np.mean(fc.demand_mult)))
        assert week[1] > week[0] + 0.05, (seed, week)
        assert month[1] > month[0], (seed, month)


def test_forecast_does_not_depend_on_family(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    """Identical observations give identical forecasts whatever the scenario family."""
    for seed in (0, 7):
        eps = [
            make_episode(world_cfg, scenarios_cfg, f, "moderate", seed)
            for f in sorted(scenarios_cfg.families)
        ]
        assert all(e.forecast_model == eps[0].forecast_model for e in eps)
        observations = _observations(eps[0])
        for day in (0, 1, 20, 60):
            obs = observations[day]
            outs: list[Forecast] = []
            for e in eps:
                fc = Forecaster(e.forecast_model, e.seed)
                for o in observations[1 : day + 1]:
                    fc.forecast(o, 1, 1)  # same observation history
                outs.append(fc.forecast(obs, 30, 10))
            assert all(o == outs[0] for o in outs)


def test_hazard_rates_match_config(drought: Episode) -> None:
    obs = _observations(drought)[0]
    h = drought.forecast_model.hazards
    fc = sample_forecast(drought.forecast_model, 3, obs, 50.0, 90, 4000)
    p_any = 1 - (1 - h.pipe_failure_daily_prob) ** 90
    frac_fail = sum(f is not None for f in fc.failures) / 4000
    assert frac_fail == pytest.approx(p_any, abs=0.03)
    assert p_any == pytest.approx(0.5, abs=0.01)  # the documented calibration target
    for f in fc.failures:
        if f is not None:
            assert h.failure_q_max_factor.low <= f.q_max_factor <= h.failure_q_max_factor.high
            assert 0 <= f.day < 90


def test_no_new_failure_while_one_is_observed(drought: Episode) -> None:
    obs = dataclasses.replace(_observations(drought)[0], failure_active=True)
    fc = sample_forecast(drought.forecast_model, 3, obs, 50.0, 90, 200)
    assert all(f is None for f in fc.failures)


def test_hazards_off_gives_no_failures(drought: Episode) -> None:
    obs = _observations(drought)[0]
    fc = sample_forecast(no_hazards(drought.forecast_model), 3, obs, 50.0, 90, 200)
    assert all(f is None for f in fc.failures)
