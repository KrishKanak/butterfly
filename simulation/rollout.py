"""Planning-model rollouts (SPEC.md v0.3 §6.3, §7).

A rollout takes only an ``Observation`` and a ``PlanningModel``: it has no parameter
through which hidden world state could reach it.

Rollout-algorithm form (Bertsekas): the candidate plan's actions apply from the decision day
until the first point where the real loop would replan (the 7-day cadence, or earlier on a
pipe failure or a low-storage crossing, using the same rule as ``simulation.runner``). From
then on a reactive **base policy** decides at each replan point, on exact observations of the
rollout's own simulated state. With no base policy the plan is simply held (``hold_plan``):
its effects persist and nothing else is done, which is the open-loop evaluation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from simulation.actions import Action, Rejected, apply_action
from simulation.engine import step
from simulation.mismatch import PlanningModel, belief_state
from simulation.observe import observe
from simulation.replan import Policy, ReplanRule, low_storage_armed_next, replan_reason
from simulation.state import Observation, PipeFailure, SimState, StepRecord


@dataclass(frozen=True, slots=True)
class RolloutResult:
    final_state: SimState
    records: tuple[StepRecord, ...]
    rejections: tuple[str, ...]
    handover_offset: int | None  # day offset at which the base policy took over, if it did
    base_decisions: tuple[tuple[int, tuple[Action, ...]], ...]  # (offset, actions)


def rollout(
    obs: Observation,
    model: PlanningModel,
    inflow_ml: Sequence[float],
    demand_mult: Sequence[float],
    actions_by_offset: Mapping[int, Sequence[Action]] | None = None,
    failure: PipeFailure | None = None,
    base_policy: Policy | None = None,
    replan: ReplanRule | None = None,
) -> RolloutResult:
    """Simulate ``len(inflow_ml)`` days from the believed current state.

    ``actions_by_offset[k]`` (the candidate plan) is applied at the start of day
    ``obs.day + k`` while the plan is in control. ``failure`` is a hypothetical failure drawn
    by the forecast hazard model, never the world's. ``base_policy`` and ``replan`` go
    together: when given, the base policy takes control at the first replan point after the
    decision day and candidate actions scheduled from then on are dropped.
    """
    if (base_policy is None) != (replan is None):
        raise ValueError("base_policy and replan must be given together")
    state = belief_state(obs, model)
    params = model.params
    records: list[StepRecord] = []
    rejections: list[str] = []
    base_decisions: list[tuple[int, tuple[Action, ...]]] = []
    plan = actions_by_offset or {}
    handover: int | None = None
    last_replan = obs.day
    armed = True
    if replan is not None:
        armed = low_storage_armed_next(True, obs.storage_frac, replan)
    prev: StepRecord | None = None
    for k, (inflow, mult) in enumerate(zip(inflow_ml, demand_mult, strict=True)):
        actions: Sequence[Action] = () if handover is not None else plan.get(k, ())
        if base_policy is not None and replan is not None and k > 0:
            o = observe(state, obs.capacity_ml, prev, None)
            reason = replan_reason(o, last_replan, armed, replan)
            armed = low_storage_armed_next(armed, o.storage_frac, replan)
            if reason is not None:
                if handover is None:
                    handover = k  # the candidate plan's interval ends here
                last_replan = o.day
                actions = tuple(base_policy.decide(o))
                base_decisions.append((k, tuple(actions)))
        for action in actions:
            result = apply_action(state, action, params)
            if isinstance(result, Rejected):
                rejections.append(result.reason)
            state = result.state
        state, prev = step(state, params, inflow, mult, failure)
        records.append(prev)
    return RolloutResult(state, tuple(records), tuple(rejections), handover, tuple(base_decisions))
