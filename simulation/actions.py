"""Typed actions and their hard-constraint checks (SPEC.md §6.4).

``apply_action`` is the single place where an action changes state. It is the core the
Phase 3 decision gate wraps. A rejected action returns the *same* state object, so a
rejection can never leave a partial change behind.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from simulation.state import ImportOrder, RepairState, SimState, WorldParams


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SetRestriction(_Action):
    kind: Literal["set_restriction"] = "set_restriction"
    level: int = Field(ge=0, le=3)


class SetDistrictPriority(_Action):
    """Priority weights for allocation. Essential demand is always served first."""

    kind: Literal["set_district_priority"] = "set_district_priority"
    weights: dict[str, float]

    @field_validator("weights")
    @classmethod
    def _positive(cls, v: dict[str, float]) -> dict[str, float]:
        if not v or any(not (w > 0 and math.isfinite(w)) for w in v.values()):
            raise ValueError("weights must be non-empty, positive and finite")
        return v


class StartRepair(_Action):
    kind: Literal["start_repair"] = "start_repair"
    project_id: str = Field(min_length=1)


class OrderImport(_Action):
    """Deliver ``volume_ml`` in equal daily amounts over ``days`` days after the lead time."""

    kind: Literal["order_import"] = "order_import"
    volume_ml: float = Field(gt=0)
    days: int = Field(ge=1)


class NoChange(_Action):
    kind: Literal["no_change"] = "no_change"


Action = Annotated[
    SetRestriction | SetDistrictPriority | StartRepair | OrderImport | NoChange,
    Field(discriminator="kind"),
]
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


@dataclass(frozen=True, slots=True)
class Applied:
    state: SimState
    cost_usd: float


@dataclass(frozen=True, slots=True)
class Rejected:
    state: SimState
    reason: str


ApplyResult = Applied | Rejected


def import_cost_usd(volume_ml: float, params: WorldParams) -> float:
    return params.import_order_fee_usd + volume_ml * params.import_cost_usd_per_ml


def apply_action(state: SimState, action: Action, params: WorldParams) -> ApplyResult:
    """Validate ``action`` against hard constraints and apply it, or reject unchanged."""
    match action:
        case NoChange():
            return Applied(state, 0.0)
        case SetRestriction(level=level):
            return Applied(dataclasses.replace(state, restriction=level), 0.0)
        case SetDistrictPriority(weights=weights):
            return _apply_priority(state, weights, params)
        case StartRepair(project_id=pid):
            return _apply_repair(state, pid, params)
        case OrderImport(volume_ml=volume, days=days):
            return _apply_import(state, volume, days, params)


def _apply_priority(state: SimState, weights: dict[str, float], params: WorldParams) -> ApplyResult:
    if set(weights) != set(params.district_ids):
        return Rejected(state, "priority weights must name every district exactly once")
    return Applied(
        dataclasses.replace(state, priorities=tuple(weights[d] for d in params.district_ids)),
        0.0,
    )


def _apply_repair(state: SimState, pid: str, params: WorldParams) -> ApplyResult:
    if pid not in params.repair_ids:
        return Rejected(state, f"unknown repair project {pid!r}")
    idx = params.repair_ids.index(pid)
    current = state.repairs[idx]
    if current.status != "available":
        return Rejected(state, f"repair {pid!r} is {current.status}")
    active = sum(1 for r in state.repairs if r.status == "in_progress")
    if active >= params.repairs_max_concurrent:
        return Rejected(state, "repair concurrency limit reached")
    cost = params.repair_cost_usd[idx]
    if cost > state.budget_usd:
        return Rejected(state, "insufficient budget for repair")
    started = RepairState(
        id=pid,
        status="in_progress",
        start_day=state.day,
        finish_day=state.day + params.repair_duration_days[idx],
    )
    repairs = (*state.repairs[:idx], started, *state.repairs[idx + 1 :])
    return Applied(
        dataclasses.replace(
            state,
            repairs=repairs,
            budget_usd=state.budget_usd - cost,
            spend_usd=state.spend_usd + cost,
        ),
        cost,
    )


def _apply_import(state: SimState, volume: float, days: int, params: WorldParams) -> ApplyResult:
    if days > params.import_max_days:
        return Rejected(state, f"import window exceeds {params.import_max_days} days")
    rate = volume / days
    start = state.day + params.import_lead_time_days
    end = start + days
    for d in range(start, end):
        booked = sum(o.ml_per_day for o in state.imports if o.start_day <= d < o.end_day)
        if booked + rate > params.import_max_ml_per_day:
            return Rejected(state, "import exceeds the per-day delivery cap")
    cost = import_cost_usd(volume, params)
    if cost > state.budget_usd:
        return Rejected(state, "insufficient budget for import")
    order = ImportOrder(
        start_day=start, end_day=end, ml_per_day=rate, delivery_point=params.import_delivery_point
    )
    return Applied(
        dataclasses.replace(
            state,
            imports=(*state.imports, order),
            budget_usd=state.budget_usd - cost,
            spend_usd=state.spend_usd + cost,
        ),
        cost,
    )
