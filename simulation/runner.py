"""Episode construction and the authoritative-world loop (SPEC.md §5 replan cadence).

Phase 1 applies actions with ``apply_action`` directly; Phase 3 replaces that call with
the decision gate. Policies receive only ``Observation`` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from simulation.actions import Action, Applied, apply_action
from simulation.config import ScenariosConfig, WorldConfig, config_hash
from simulation.engine import step
from simulation.forecast import ForecastModel, build_forecast_model
from simulation.mismatch import (
    MismatchDraw,
    PlanningModel,
    build_planning_model,
    draw_mismatch,
    true_params,
)
from simulation.observe import ObservationNoise, build_observation_noise, observe
from simulation.rng import Stream, stream_rng
from simulation.scenarios import Exogenous, build_exogenous
from simulation.state import Observation, SimState, StepRecord, WorldParams, initial_state


@dataclass(frozen=True, slots=True)
class Episode:
    """One seeded episode. Holds hidden world data; never hand this to a planner."""

    seed: int
    family: str
    mismatch_level: str
    world_cfg: WorldConfig
    params: WorldParams  # true parameters
    exogenous: Exogenous
    noise: ObservationNoise
    initial_state: SimState
    mismatch: MismatchDraw
    planning_model: PlanningModel
    forecast_model: ForecastModel
    config_hash: str


def make_episode(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    family: str,
    mismatch_level: str,
    seed: int,
) -> Episode:
    fam = scenarios_cfg.families[family]
    nominal = WorldParams.from_config(world_cfg, fam)
    draw = draw_mismatch(
        mismatch_level,
        scenarios_cfg.mismatch_levels[mismatch_level],
        len(nominal.repair_ids),
        stream_rng(seed, Stream.MISMATCH),
    )
    params = true_params(nominal, draw)
    return Episode(
        seed=seed,
        family=family,
        mismatch_level=mismatch_level,
        world_cfg=world_cfg,
        params=params,
        exogenous=build_exogenous(world_cfg, fam, stream_rng(seed, Stream.WORLD)),
        noise=build_observation_noise(
            world_cfg.observation_noise,
            world_cfg.episode_days,
            len(world_cfg.districts),
            stream_rng(seed, Stream.OBSERVATION),
        ),
        initial_state=initial_state(params, fam, world_cfg),
        mismatch=draw,
        planning_model=build_planning_model(nominal, draw, world_cfg),
        forecast_model=build_forecast_model(world_cfg, nominal, draw),
        config_hash=config_hash(world_cfg, scenarios_cfg),
    )


class Policy(Protocol):
    def decide(self, obs: Observation) -> Sequence[Action]: ...


@dataclass(frozen=True, slots=True)
class DecisionLog:
    day: int
    reason: str
    actions: tuple[Action, ...]
    outcomes: tuple[str, ...]  # "applied" or the rejection reason, per action


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    records: tuple[StepRecord, ...]
    decisions: tuple[DecisionLog, ...]
    final_state: SimState
    observations: tuple[Observation, ...] = ()  # what the planner saw each day, before acting


def replan_reason(
    obs: Observation, last_replan_day: int | None, low_storage_armed: bool, cfg: WorldConfig
) -> str | None:
    """Why to replan today, or None.

    The low-storage trigger fires once when storage falls below ``replan_storage_frac``
    while armed; see ``low_storage_armed_next`` for re-arming.
    """
    if last_replan_day is None:
        return "start"
    if obs.failure_day is not None and obs.failure_day == obs.day - 1:
        return "pipe_failure"
    if low_storage_armed and obs.storage_frac < cfg.replan_storage_frac:
        return "low_storage"
    if obs.day - last_replan_day >= cfg.replan_every_days:
        return "cadence"
    return None


def low_storage_armed_next(armed: bool, storage_frac: float, cfg: WorldConfig) -> bool:
    """Disarm below the trigger level; re-arm only after recovering above the re-arm level."""
    if storage_frac < cfg.replan_storage_frac:
        return False
    if storage_frac > cfg.replan_storage_rearm_frac:
        return True
    return armed


def run_episode(ep: Episode, policy: Policy) -> EpisodeResult:
    state = ep.initial_state
    prev_rec: StepRecord | None = None
    last_replan: int | None = None
    low_armed = True
    records: list[StepRecord] = []
    decisions: list[DecisionLog] = []
    observations: list[Observation] = []
    exo = ep.exogenous
    for day in range(ep.world_cfg.episode_days):
        obs = observe(state, ep.params.capacity_ml, prev_rec, ep.noise)
        observations.append(obs)
        reason = replan_reason(obs, last_replan, low_armed, ep.world_cfg)
        low_armed = low_storage_armed_next(low_armed, obs.storage_frac, ep.world_cfg)
        if reason is not None:
            last_replan = day
            actions = tuple(policy.decide(obs))
            outcomes: list[str] = []
            for action in actions:
                result = apply_action(state, action, ep.params)
                outcomes.append("applied" if isinstance(result, Applied) else result.reason)
                state = result.state
            decisions.append(DecisionLog(day, reason, actions, tuple(outcomes)))
        state, prev_rec = step(
            state, ep.params, exo.inflow_ml[day], exo.demand_mult[day], exo.failure
        )
        records.append(prev_rec)
    return EpisodeResult(tuple(records), tuple(decisions), state, tuple(observations))
