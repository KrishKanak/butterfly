"""Model mismatch: the agent's planning model vs the true world (SPEC.md §6.3).

Errors are drawn once per episode from the MISMATCH stream and recorded:
  * leakage, elasticity, forecast bias: random sign x magnitude ~ U[0.5x, x] (relative);
  * repair delay: uniform integer in [0, max] days per project; the world's true duration
    is nominal + delay while the planner believes the nominal duration.

The planner never receives true parameters. It plans with ``PlanningModel`` and a
``belief_state`` built only from an ``Observation``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from simulation.config import EMERGENCY_REPAIR_ID, MismatchLevel, ScenarioFamily, WorldConfig
from simulation.state import Observation, RepairState, SimState, WorldParams


@dataclass(frozen=True, slots=True)
class MismatchDraw:
    level: str
    leakage_error: float
    elasticity_error: float
    forecast_bias: float
    repair_delay_days: tuple[int, ...]  # aligned with WorldParams.repair_ids


def _signed_magnitude(rng: np.random.Generator, x: float) -> float:
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return sign * float(rng.uniform(0.5 * x, x))


def draw_mismatch(
    name: str, level: MismatchLevel, n_repairs: int, rng: np.random.Generator
) -> MismatchDraw:
    """Draw one episode's errors. The number of draws is the same for every level."""
    lam = _signed_magnitude(rng, level.leakage_error_frac)
    eps = _signed_magnitude(rng, level.elasticity_error_frac)
    bias = _signed_magnitude(rng, level.forecast_bias_frac)
    delays = rng.integers(0, level.repair_delay_max_days + 1, size=n_repairs)
    return MismatchDraw(
        level=name,
        leakage_error=lam,
        elasticity_error=eps,
        forecast_bias=bias,
        repair_delay_days=tuple(int(d) for d in delays),
    )


def true_params(nominal: WorldParams, draw: MismatchDraw) -> WorldParams:
    """World parameters: repairs take nominal + delay days."""
    return dataclasses.replace(
        nominal,
        repair_duration_days=tuple(
            d + e for d, e in zip(nominal.repair_duration_days, draw.repair_delay_days, strict=True)
        ),
    )


def planning_params(nominal: WorldParams, draw: MismatchDraw) -> WorldParams:
    """Believed parameters: biased leakage and elasticity, nominal repair durations."""
    lam = nominal.leakage_frac * (1.0 + draw.leakage_error)
    lam = min(max(lam, nominal.leakage_min_frac), nominal.leakage_max_frac)
    eps = min(max(nominal.restriction_elasticity * (1.0 + draw.elasticity_error), 0.0), 1.0)
    return dataclasses.replace(nominal, leakage_frac=lam, restriction_elasticity=eps)


@dataclass(frozen=True, slots=True)
class PlanningModel:
    """Everything the agent's rollouts may use. Contains no hidden world values."""

    params: WorldParams
    forecast_bias: float
    inflow_mean_ml_per_day: float  # public climatology of the scenario family
    inflow_phi: float
    inflow_sigma: float
    demand_phi: float
    demand_sigma: float
    believed_failure_leakage_add: float  # midpoint of the public scenario range
    believed_failure_q_max_factor: float


def build_planning_model(
    nominal: WorldParams, draw: MismatchDraw, cfg: WorldConfig, family: ScenarioFamily
) -> PlanningModel:
    f = family.pipe_failure
    return PlanningModel(
        params=planning_params(nominal, draw),
        forecast_bias=draw.forecast_bias,
        inflow_mean_ml_per_day=family.inflow_mean_ml_per_day,
        inflow_phi=cfg.inflow_process.ar1_phi,
        inflow_sigma=cfg.inflow_process.sigma,
        demand_phi=cfg.demand.noise.ar1_phi,
        demand_sigma=cfg.demand.noise.sigma,
        believed_failure_leakage_add=(
            0.5 * (f.leakage_increase.low + f.leakage_increase.high) if f else 0.0
        ),
        believed_failure_q_max_factor=(
            0.5 * (f.q_max_factor.low + f.q_max_factor.high) if f else 1.0
        ),
    )


def belief_state(obs: Observation, model: PlanningModel) -> SimState:
    """The planner's reconstruction of the current state from an observation alone.

    Leakage is the believed nominal value adjusted by the believed effects of completed
    repairs and an observed failure. An in-progress repair is assumed to finish after its
    nominal duration, or tomorrow if that has already passed.
    """
    p = model.params
    reduction = 0.0
    repairs: list[RepairState] = []
    for i, r in enumerate(obs.repairs):
        finish: int | None = None
        if r.status == "in_progress" and r.start_day is not None:
            finish = max(r.start_day + p.repair_duration_days[i], obs.day + 1)
        if r.status == "done" and r.id != EMERGENCY_REPAIR_ID:
            reduction += p.repair_reduction[i]
        repairs.append(RepairState(r.id, r.status, r.start_day, finish))
    return SimState(
        day=obs.day,
        storage_ml=obs.storage_ml,
        restriction=obs.restriction,
        priorities=obs.priorities,
        budget_usd=obs.budget_usd,
        spend_usd=obs.spend_usd,
        repairs=tuple(repairs),
        imports=obs.imports,
        satisfaction=obs.satisfaction,
        leakage_reduction=reduction,
        failure_leakage_add=model.believed_failure_leakage_add if obs.failure_active else 0.0,
        failure_q_max_factor=model.believed_failure_q_max_factor if obs.failure_active else 1.0,
        failure_day=obs.failure_day,
    )
