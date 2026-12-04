"""Probabilistic inflow/demand forecasts for the planner (SPEC.md §6.3, §7).

Samples come from the same stochastic process family as the world, conditioned only on
the last *observed* inflow, with the episode's forecast bias applied. They never read the
hidden realization or scheduled disruptions. Each decision day has its own seed, so all
plans in a decision share identical samples (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulation.mismatch import PlanningModel
from simulation.rng import forecast_rng
from simulation.scenarios import ar1_log_multipliers


@dataclass(frozen=True, slots=True)
class Forecast:
    day: int
    inflow_ml: tuple[tuple[float, ...], ...]  # [sample][horizon day]
    demand_mult: tuple[tuple[float, ...], ...]  # [sample][horizon day]


def sample_forecast(
    model: PlanningModel,
    root_seed: int,
    day: int,
    last_inflow_obs_ml: float | None,
    horizon_days: int,
    n_samples: int,
) -> Forecast:
    rng = forecast_rng(root_seed, day)
    mu = model.inflow_mean_ml_per_day
    sig = model.inflow_sigma
    x0: float | None = None
    if last_inflow_obs_ml is not None and last_inflow_obs_ml > 0 and mu > 0:
        x0 = math.log(last_inflow_obs_ml / mu) + 0.5 * sig * sig
    scale = mu * (1.0 + model.forecast_bias)
    inflow: list[tuple[float, ...]] = []
    demand: list[tuple[float, ...]] = []
    for _ in range(n_samples):
        im = ar1_log_multipliers(rng, horizon_days, model.inflow_phi, sig, x0)
        dm = ar1_log_multipliers(rng, horizon_days, model.demand_phi, model.demand_sigma, 0.0)
        inflow.append(tuple(float(v) * scale for v in im))
        demand.append(tuple(float(v) for v in dm))
    return Forecast(day=day, inflow_ml=tuple(inflow), demand_mult=tuple(demand))
