"""Exogenous world trajectories per scenario family (SPEC.md §6.1 hidden state, §9.4).

The whole trajectory (inflow, demand multipliers, scheduled disruptions) is drawn from
the WORLD stream at episode start, so world randomness never depends on actions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.config import ScenarioFamily, WorldConfig
from simulation.state import PipeFailure


@dataclass(frozen=True, slots=True)
class DemandSurge:
    start_day: int
    duration_days: int
    multiplier: float


@dataclass(frozen=True, slots=True)
class Exogenous:
    """Hidden world inputs for every day of the episode."""

    inflow_ml: tuple[float, ...]
    demand_mult: tuple[float, ...]
    surge: DemandSurge | None
    failure: PipeFailure | None


def ar1_log_multipliers(
    rng: np.random.Generator, n: int, phi: float, sigma: float, x0: float | None = None
) -> np.ndarray:
    """Unit-mean lognormal multipliers driven by a stationary AR(1) in log space.

    Marginal std of the log is ``sigma``; ``exp(x - sigma**2/2)`` makes the mean 1.
    If ``x0`` is given the path continues from that log state instead of a fresh draw.
    """
    z = rng.standard_normal(n)
    innov = np.sqrt(1.0 - phi * phi) * sigma
    x = np.empty(n)
    prev = float(z[0] * sigma) if x0 is None else phi * x0 + innov * float(z[0])
    x[0] = prev
    for t in range(1, n):
        prev = phi * prev + innov * float(z[t])
        x[t] = prev
    return np.exp(x - 0.5 * sigma * sigma)


def build_exogenous(
    cfg: WorldConfig, family: ScenarioFamily, rng: np.random.Generator
) -> Exogenous:
    """Draw the hidden trajectory for one episode. Draw order is fixed for reproducibility."""
    n = cfg.episode_days
    inflow = family.inflow_mean_ml_per_day * ar1_log_multipliers(
        rng, n, cfg.inflow_process.ar1_phi, cfg.inflow_process.sigma
    )
    demand = ar1_log_multipliers(rng, n, cfg.demand.noise.ar1_phi, cfg.demand.noise.sigma)

    surge: DemandSurge | None = None
    if family.demand_surge is not None:
        s = family.demand_surge
        surge = DemandSurge(
            start_day=int(rng.integers(s.start_day.low, s.start_day.high + 1)),
            duration_days=int(rng.integers(s.duration_days.low, s.duration_days.high + 1)),
            multiplier=float(rng.uniform(s.multiplier.low, s.multiplier.high)),
        )
        end = min(surge.start_day + surge.duration_days, n)
        demand[surge.start_day : end] *= surge.multiplier

    failure: PipeFailure | None = None
    if family.pipe_failure is not None:
        f = family.pipe_failure
        failure = PipeFailure(
            day=int(rng.integers(f.day.low, f.day.high + 1)),
            leakage_increase=float(rng.uniform(f.leakage_increase.low, f.leakage_increase.high)),
            q_max_factor=float(rng.uniform(f.q_max_factor.low, f.q_max_factor.high)),
        )

    return Exogenous(
        inflow_ml=tuple(float(v) for v in inflow),
        demand_mult=tuple(float(v) for v in demand),
        surge=surge,
        failure=failure,
    )
