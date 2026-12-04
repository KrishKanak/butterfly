"""Probabilistic forecasts for the planner (SPEC.md v0.3 §6.3, §7).

The forecast model is public and identical for every scenario family, so a forecast can
never reveal the family:

* inflow: lognormal AR(1) around a mean estimated from observed inflows, shrunk towards a
  public prior; continues from the last observed inflow; the episode's forecast bias
  scales it;
* demand: an observed demand anomaly (metered deliveries / believed nominal demand) that
  decays at ``demand_anomaly_decay`` per day, times fresh stationary AR(1) noise;
* hazards: a pipe failure and a demand surge may start on any future day with the public
  daily probabilities; sizes are drawn from the public ranges. At most one of each per
  sample, and no new failure while one is already observed.

Forecasts never read the hidden realization. Each decision day has its own seed, so all
plans in a decision share identical samples (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulation.config import ForecastHazardsConfig, WorldConfig
from simulation.mismatch import MismatchDraw, planning_params
from simulation.rng import forecast_rng
from simulation.scenarios import ar1_log_multipliers
from simulation.state import Observation, PipeFailure, WorldParams


@dataclass(frozen=True, slots=True)
class ForecastModel:
    """Public forecast model plus the episode's forecast bias. Family-independent."""

    essential_ml: tuple[float, ...]
    discretionary_ml: tuple[float, ...]
    restriction_elasticity: float  # believed (mismatched) value
    forecast_bias: float
    inflow_prior_mean_ml_per_day: float
    inflow_prior_weight_days: float
    inflow_phi: float
    inflow_sigma: float
    demand_phi: float
    demand_sigma: float
    demand_anomaly_decay: float
    hazards: ForecastHazardsConfig


def build_forecast_model(
    cfg: WorldConfig, nominal: WorldParams, draw: MismatchDraw
) -> ForecastModel:
    believed = planning_params(nominal, draw)
    f = cfg.forecast
    return ForecastModel(
        essential_ml=believed.essential_ml,
        discretionary_ml=believed.discretionary_ml,
        restriction_elasticity=believed.restriction_elasticity,
        forecast_bias=draw.forecast_bias,
        inflow_prior_mean_ml_per_day=f.inflow_prior_mean_ml_per_day,
        inflow_prior_weight_days=f.inflow_prior_weight_days,
        inflow_phi=cfg.inflow_process.ar1_phi,
        inflow_sigma=cfg.inflow_process.sigma,
        demand_phi=cfg.demand.noise.ar1_phi,
        demand_sigma=cfg.demand.noise.sigma,
        demand_anomaly_decay=f.demand_anomaly_decay,
        hazards=f.hazards,
    )


@dataclass(frozen=True, slots=True)
class Forecast:
    day: int
    inflow_ml: tuple[tuple[float, ...], ...]  # [sample][horizon day]
    demand_mult: tuple[tuple[float, ...], ...]  # [sample][horizon day]
    failures: tuple[PipeFailure | None, ...]  # [sample]; absolute day of a sampled failure


def observed_demand_index(obs: Observation, model: ForecastModel) -> float | None:
    """Yesterday's metered deliveries relative to believed nominal demand at that restriction.

    ``obs.restriction`` is the level in force yesterday (observations precede today's
    actions). Deliveries show only demand that was served, so under a shortfall this
    index is a lower bound on true demand.
    """
    if obs.prev_metered_delivery_ml is None:
        return None
    factor = 1.0 - model.restriction_elasticity * obs.restriction / 3.0
    expected = math.fsum(model.essential_ml) + factor * math.fsum(model.discretionary_ml)
    if expected <= 0:
        return None
    return math.fsum(obs.prev_metered_delivery_ml) / expected


def sample_forecast(
    model: ForecastModel,
    root_seed: int,
    obs: Observation,
    inflow_mean_ml_per_day: float,
    horizon_days: int,
    n_samples: int,
) -> Forecast:
    """Draw ``n_samples`` paths of ``horizon_days`` starting at ``obs.day``.

    Every sample consumes the same number of random draws, so sample ``i`` is identical
    whatever happens in other samples.
    """
    rng = forecast_rng(root_seed, obs.day)
    h = model.hazards
    sig = model.inflow_sigma
    mu = inflow_mean_ml_per_day
    last = obs.prev_inflow_obs_ml
    x0 = math.log(last / mu) + 0.5 * sig * sig if last and last > 0 and mu > 0 else None
    index = observed_demand_index(obs, model)
    anomaly0 = math.log(index) if index and index > 0 else 0.0
    anomaly = np.exp(anomaly0 * model.demand_anomaly_decay ** np.arange(1, horizon_days + 1))
    scale = mu * (1.0 + model.forecast_bias)
    leak_rng, q_rng = h.failure_leakage_increase, h.failure_q_max_factor

    inflow: list[tuple[float, ...]] = []
    demand: list[tuple[float, ...]] = []
    failures: list[PipeFailure | None] = []
    for _ in range(n_samples):
        im = ar1_log_multipliers(rng, horizon_days, model.inflow_phi, sig, x0)
        noise = ar1_log_multipliers(rng, horizon_days, model.demand_phi, model.demand_sigma)
        fail_u = rng.random(horizon_days)
        fail_leak = float(rng.uniform(leak_rng.low, leak_rng.high))
        fail_q = float(rng.uniform(q_rng.low, q_rng.high))
        surge_u = rng.random(horizon_days)
        surge_mult = float(rng.uniform(h.surge_multiplier.low, h.surge_multiplier.high))
        surge_len = int(rng.integers(h.surge_duration_days.low, h.surge_duration_days.high + 1))

        dm = anomaly * noise
        onsets = np.flatnonzero(surge_u < h.surge_onset_daily_prob)
        if onsets.size:
            start = int(onsets[0])
            dm[start : start + surge_len] *= surge_mult
        failure: PipeFailure | None = None
        hits = np.flatnonzero(fail_u < h.pipe_failure_daily_prob)
        if hits.size and not obs.failure_active:
            failure = PipeFailure(obs.day + int(hits[0]), fail_leak, fail_q)

        inflow.append(tuple(float(v) * scale for v in im))
        demand.append(tuple(float(v) for v in dm))
        failures.append(failure)
    return Forecast(
        day=obs.day,
        inflow_ml=tuple(inflow),
        demand_mult=tuple(demand),
        failures=tuple(failures),
    )


class Forecaster:
    """Planner-facing forecast source for one episode.

    Keeps the root seed private, so planner code never holds a seed that could regenerate
    the WORLD stream. Remembers the inflows it has observed (one per decision day) to
    estimate the inflow mean, shrunk towards the public prior.
    """

    __slots__ = ("_inflow_obs", "_model", "_root_seed")

    def __init__(self, model: ForecastModel, root_seed: int) -> None:
        self._model = model
        self._root_seed = root_seed
        self._inflow_obs: dict[int, float] = {}

    def inflow_mean_estimate(self) -> float:
        m = self._model
        weight = m.inflow_prior_weight_days + len(self._inflow_obs)
        if weight <= 0:
            return m.inflow_prior_mean_ml_per_day
        prior = m.inflow_prior_weight_days * m.inflow_prior_mean_ml_per_day
        return (prior + math.fsum(self._inflow_obs.values())) / weight

    def forecast(self, obs: Observation, horizon_days: int, n_samples: int) -> Forecast:
        if obs.prev_inflow_obs_ml is not None:
            self._inflow_obs[obs.day - 1] = obs.prev_inflow_obs_ml
        return sample_forecast(
            self._model,
            self._root_seed,
            obs,
            self.inflow_mean_estimate(),
            horizon_days,
            n_samples,
        )
