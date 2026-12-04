"""Probabilistic inflow/demand forecasts for the planner (SPEC.md §6.3, §7).

Samples come from the same stochastic process family as the world, conditioned only on
the last *observed* inflow and the last *observed* demand index, with the episode's
forecast bias applied to inflow. They never read the
hidden realization or scheduled disruptions. Each decision day has its own seed, so all
plans in a decision share identical samples (common random numbers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulation.mismatch import PlanningModel
from simulation.rng import forecast_rng
from simulation.scenarios import ar1_log_multipliers
from simulation.state import Observation


@dataclass(frozen=True, slots=True)
class Forecast:
    day: int
    inflow_ml: tuple[tuple[float, ...], ...]  # [sample][horizon day]
    demand_mult: tuple[tuple[float, ...], ...]  # [sample][horizon day]


def observed_demand_index(obs: Observation, model: PlanningModel) -> float | None:
    """Yesterday's metered deliveries relative to believed nominal demand at that restriction.

    ``obs.restriction`` is the level that was in force yesterday (observations are taken
    before today's actions). Deliveries only reveal demand that was actually served, so
    under a supply shortfall this index is a lower bound on true demand.
    """
    if obs.prev_metered_delivery_ml is None:
        return None
    p = model.params
    factor = 1.0 - p.restriction_elasticity * obs.restriction / 3.0
    expected = math.fsum(p.essential_ml) + factor * math.fsum(p.discretionary_ml)
    if expected <= 0:
        return None
    return math.fsum(obs.prev_metered_delivery_ml) / expected


def _log_state(observed_ratio: float | None, sigma: float) -> float | None:
    """AR(1) log state implied by an observed ratio to the mean (inverse of exp(x - s^2/2))."""
    if observed_ratio is None or observed_ratio <= 0:
        return None
    return math.log(observed_ratio) + 0.5 * sigma * sigma


def sample_forecast(
    model: PlanningModel,
    root_seed: int,
    day: int,
    last_inflow_obs_ml: float | None,
    horizon_days: int,
    n_samples: int,
    last_demand_index: float | None = None,
) -> Forecast:
    """Draw ``n_samples`` paths of ``horizon_days``. Each path continues the AR(1) process
    from the last observed value when one is given, else starts from the stationary law."""
    rng = forecast_rng(root_seed, day)
    mu = model.inflow_mean_ml_per_day
    sig = model.inflow_sigma
    x0 = _log_state(last_inflow_obs_ml / mu if last_inflow_obs_ml and mu > 0 else None, sig)
    y0 = _log_state(last_demand_index, model.demand_sigma)
    scale = mu * (1.0 + model.forecast_bias)
    inflow: list[tuple[float, ...]] = []
    demand: list[tuple[float, ...]] = []
    for _ in range(n_samples):
        im = ar1_log_multipliers(rng, horizon_days, model.inflow_phi, sig, x0)
        dm = ar1_log_multipliers(rng, horizon_days, model.demand_phi, model.demand_sigma, y0)
        inflow.append(tuple(float(v) * scale for v in im))
        demand.append(tuple(float(v) for v in dm))
    return Forecast(day=day, inflow_ml=tuple(inflow), demand_mult=tuple(demand))


class Forecaster:
    """Planner-facing forecast source.

    Holds the episode's root seed privately so planner code can draw decision forecasts
    without ever holding a seed that could regenerate the WORLD stream.
    """

    __slots__ = ("_model", "_root_seed")

    def __init__(self, model: PlanningModel, root_seed: int) -> None:
        self._model = model
        self._root_seed = root_seed

    def forecast(self, obs: Observation, horizon_days: int, n_samples: int) -> Forecast:
        return sample_forecast(
            self._model,
            self._root_seed,
            obs.day,
            obs.prev_inflow_obs_ml,
            horizon_days,
            n_samples,
            observed_demand_index(obs, self._model),
        )
