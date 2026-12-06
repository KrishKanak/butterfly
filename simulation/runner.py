"""Episode construction and the authoritative-world loop (SPEC.md §5 replan cadence).

Phase 1 applies actions with ``apply_action`` directly; Phase 3 replaces that call with
the decision gate. Policies receive only ``Observation`` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    "DecisionPoint",
    "Episode",
    "EpisodeResult",
    "EpisodeStepper",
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


@dataclass(frozen=True, slots=True)
class DecisionPoint:
    """A replan point: the day, why it fired, and the observation the planner decides on."""

    day: int
    reason: str
    obs: Observation


class EpisodeStepper:
    """The authoritative-world loop, advanced one replan point at a time.

    ``run_episode`` drives it with a ``Policy``; the MCP session (Phase 3c) drives it from
    an external client, which calls tools between replan points. Both go through the same
    loop, so the world evolves identically however the decision is made. The stepper holds
    hidden world state: never hand it (or anything but its observations) to a planner.
    """

    def __init__(self, ep: Episode) -> None:
        self._ep = ep
        self._state = ep.initial_state
        self._prev_rec: StepRecord | None = None
        self._last_replan: int | None = None
        self._low_armed = True
        self._day = 0
        self._records: list[StepRecord] = []
        self._decisions: list[DecisionLog] = []
        self._observations: list[Observation] = []
        self._pending: DecisionPoint | None = None

    @property
    def observations(self) -> tuple[Observation, ...]:
        """Every daily observation so far, oldest first (what a planner may see)."""
        return tuple(self._observations)

    @property
    def pending(self) -> DecisionPoint | None:
        """The replan point awaiting ``apply``, if any."""
        return self._pending

    @property
    def done(self) -> bool:
        return self._pending is None and self._day >= self._ep.world_cfg.episode_days

    def next_decision(self) -> DecisionPoint | None:
        """Run days until the next replan point (returned) or the episode's end (None)."""
        if self._pending is not None:
            raise RuntimeError(f"decision on day {self._pending.day} is still pending")
        ep = self._ep
        while self._day < ep.world_cfg.episode_days:
            obs = observe(self._state, ep.params.capacity_ml, self._prev_rec, ep.noise)
            self._observations.append(obs)
            reason = replan_reason(obs, self._last_replan, self._low_armed, ep.world_cfg)
            self._low_armed = low_storage_armed_next(
                self._low_armed, obs.storage_frac, ep.world_cfg
            )
            if reason is not None:
                self._last_replan = self._day
                self._pending = DecisionPoint(self._day, reason, obs)
                return self._pending
            self._step_day()
        return None

    def apply(self, raw_actions: Sequence[Action]) -> gate.GateVerdict:
        """Pass the pending decision through the world gate, then run that day."""
        point = self._pending
        if point is None:
            raise RuntimeError("no decision is pending")
        verdict = gate.check(self._state, tuple(raw_actions), self._ep.params)
        self._state = verdict.state  # unchanged if the gate rejected the decision
        outcome = "applied" if verdict.accepted else f"rejected: {verdict.reason}"
        actions = verdict.actions
        self._decisions.append(
            DecisionLog(point.day, point.reason, actions, (outcome,) * len(actions))
        )
        self._pending = None
        self._step_day()
        return verdict

    def result(self) -> EpisodeResult:
        if not self.done:
            raise RuntimeError("episode is not finished")
        return EpisodeResult(
            tuple(self._records), tuple(self._decisions), self._state, self.observations
        )

    def _step_day(self) -> None:
        exo = self._ep.exogenous
        day = self._day
        self._state, self._prev_rec = step(
            self._state, self._ep.params, exo.inflow_ml[day], exo.demand_mult[day], exo.failure
        )
        self._records.append(self._prev_rec)
        self._day += 1


def run_episode(ep: Episode, policy: Policy) -> EpisodeResult:
    stepper = EpisodeStepper(ep)
    fed = 0  # observations already passed to a DailyObserver

    def feed() -> None:
        nonlocal fed
        if isinstance(policy, DailyObserver):
            for obs in stepper.observations[fed:]:
                policy.observe_day(obs)
        fed = len(stepper.observations)

    while (point := stepper.next_decision()) is not None:
        feed()  # every day up to and including the decision day, before ``decide``
        verdict = stepper.apply(policy.decide(point.obs))
        if isinstance(policy, GateObserver):
            policy.on_gate_verdict(point.day, verdict.accepted, verdict.reason)
    feed()
    return stepper.result()
