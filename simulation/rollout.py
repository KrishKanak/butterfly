"""Planning-model rollouts (SPEC.md §4 rules, §6.3).

A rollout takes only an ``Observation`` and a ``PlanningModel``: it has no parameter
through which hidden world state could reach it. Phase 2 builds branching on top of this.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from simulation.actions import Action, Rejected, apply_action
from simulation.engine import step
from simulation.mismatch import PlanningModel, belief_state
from simulation.state import Observation, PipeFailure, SimState, StepRecord


@dataclass(frozen=True, slots=True)
class RolloutResult:
    final_state: SimState
    records: tuple[StepRecord, ...]
    rejections: tuple[str, ...]


def rollout(
    obs: Observation,
    model: PlanningModel,
    inflow_ml: Sequence[float],
    demand_mult: Sequence[float],
    actions_by_offset: Mapping[int, Sequence[Action]] | None = None,
    failure: PipeFailure | None = None,
) -> RolloutResult:
    """Simulate ``len(inflow_ml)`` days from the believed current state.

    ``actions_by_offset[k]`` is applied at the start of day ``obs.day + k``. ``failure`` is
    a hypothetical failure drawn by the forecast hazard model, never the world's.
    """
    state = belief_state(obs, model)
    params = model.params
    records: list[StepRecord] = []
    rejections: list[str] = []
    plan = actions_by_offset or {}
    for k, (inflow, mult) in enumerate(zip(inflow_ml, demand_mult, strict=True)):
        for action in plan.get(k, ()):
            result = apply_action(state, action, params)
            if isinstance(result, Rejected):
                rejections.append(result.reason)
            state = result.state
        state, rec = step(state, params, inflow, mult, failure)
        records.append(rec)
    return RolloutResult(state, tuple(records), tuple(rejections))
