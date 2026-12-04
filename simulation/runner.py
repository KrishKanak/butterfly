"""Episode construction and the authoritative-world loop (SPEC.md §5 replan cadence).

Phase 1 applies actions with ``apply_action`` directly; Phase 3 replaces that call with
the decision gate. Policies receive only ``Observation`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from simulation import gate
from simulation.actions import Action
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
from simulation.replan import (
    DailyObserver,
    GateObserver,
    Policy,
    low_storage_armed_next,
    replan_reason,
)
from simulation.rng import Stream, stream_rng
from simulation.scenarios import Exogenous, build_exogenous
from simulation.state import Observation, SimState, StepRecord, WorldParams, initial_state

__all__ = [
    "DecisionLog",
    "Episode",
    "EpisodeResult",
    "Policy",
    "low_storage_armed_next",
    "make_episode",
    "replan_reason",
    "run_episode",
]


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


@dataclass(frozen=True, slots=True)
class DecisionLog:
    day: int
    reason: str
    actions: tuple[Action, ...]
    # per action: "applied", or "rejected: <reason>" (the gate accepts or rejects a decision whole)
    outcomes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    records: tuple[StepRecord, ...]
    decisions: tuple[DecisionLog, ...]
    final_state: SimState
    observations: tuple[Observation, ...] = ()  # what the planner saw each day, before acting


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
        if isinstance(policy, DailyObserver):
            policy.observe_day(obs)
        reason = replan_reason(obs, last_replan, low_armed, ep.world_cfg)
        low_armed = low_storage_armed_next(low_armed, obs.storage_frac, ep.world_cfg)
        if reason is not None:
            last_replan = day
            verdict = gate.check(state, tuple(policy.decide(obs)), ep.params)
            state = verdict.state  # unchanged if the gate rejected the decision
            if isinstance(policy, GateObserver):
                policy.on_gate_verdict(day, verdict.accepted, verdict.reason)
            outcome = "applied" if verdict.accepted else f"rejected: {verdict.reason}"
            actions = verdict.actions
            decisions.append(DecisionLog(day, reason, actions, (outcome,) * len(actions)))
        state, prev_rec = step(
            state, ep.params, exo.inflow_ml[day], exo.demand_mult[day], exo.failure
        )
        records.append(prev_rec)
    return EpisodeResult(tuple(records), tuple(decisions), state, tuple(observations))
