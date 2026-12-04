"""Noisy observations of the world (SPEC.md §4 rules; Phase 1 change request 2).

Storage is read exactly; the previous day's gauged inflow and metered district deliveries
carry mean-preserving multiplicative lognormal noise. Noise is pre-drawn from the
OBSERVATION stream, so turning it on or off never changes the world trajectory, and
leakage cannot be back-calculated exactly from one day of data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.config import ObservationNoiseConfig
from simulation.state import Observation, RepairObs, SimState, StepRecord


@dataclass(frozen=True, slots=True)
class ObservationNoise:
    """Per-day multiplicative noise factors (mean 1)."""

    inflow_factor: tuple[float, ...]
    delivery_factor: tuple[tuple[float, ...], ...]  # [day][district]


def build_observation_noise(
    cfg: ObservationNoiseConfig, days: int, n_districts: int, rng: np.random.Generator
) -> ObservationNoise:
    zi = rng.standard_normal(days)
    zd = rng.standard_normal((days, n_districts))
    si, sd = cfg.inflow_sigma, cfg.delivery_sigma
    fi = np.exp(si * zi - 0.5 * si * si)
    fd = np.exp(sd * zd - 0.5 * sd * sd)
    return ObservationNoise(
        inflow_factor=tuple(float(v) for v in fi),
        delivery_factor=tuple(tuple(float(v) for v in row) for row in fd),
    )


def observe(
    state: SimState,
    capacity_ml: float,
    prev: StepRecord | None,
    noise: ObservationNoise | None,
) -> Observation:
    """Build the permitted observation at the start of ``state.day``.

    ``noise=None`` gives exact readings; planning rollouts use it to observe their own
    simulated (believed) state, which holds no hidden world values.
    """
    if prev is None:
        inflow_obs = None
        metered = None
        prev_storage = None
        prev_res = None
        prev_dist = None
    else:
        inflow_obs = prev.inflow_ml * (noise.inflow_factor[prev.day] if noise else 1.0)
        factors = (
            noise.delivery_factor[prev.day] if noise else (1.0,) * len(prev.served_essential_ml)
        )
        metered = tuple(
            (e + g) * f
            for e, g, f in zip(
                prev.served_essential_ml, prev.served_discretionary_ml, factors, strict=True
            )
        )
        prev_storage = prev.storage_start_ml
        prev_res = prev.import_reservoir_ml
        prev_dist = prev.import_district_used_ml
    return Observation(
        day=state.day,
        storage_ml=state.storage_ml,
        capacity_ml=capacity_ml,
        restriction=state.restriction,
        priorities=state.priorities,
        budget_usd=state.budget_usd,
        spend_usd=state.spend_usd,
        satisfaction=state.satisfaction,
        repairs=tuple(RepairObs(r.id, r.status, r.start_day) for r in state.repairs),
        imports=state.imports,
        failure_active=state.failure_day is not None,
        failure_day=state.failure_day,
        prev_storage_ml=prev_storage,
        prev_inflow_obs_ml=inflow_obs,
        prev_metered_delivery_ml=metered,
        prev_import_reservoir_ml=prev_res,
        prev_import_district_used_ml=prev_dist,
    )
