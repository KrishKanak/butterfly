"""World state, parameters and records (SPEC.md §6.1).

All types are frozen, slotted dataclasses: a snapshot is a reference, never a copy, and
nothing downstream can mutate a parent state. ``WorldParams`` is used both for the true
world and for the agent's planning model; mismatch is expressed only by passing a
different ``WorldParams`` (SPEC.md §6.3).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from simulation.config import EMERGENCY_REPAIR_ID, ScenarioFamily, WorldConfig

RepairStatus = Literal["locked", "available", "in_progress", "done"]
DeliveryPoint = Literal["reservoir", "district"]


@dataclass(frozen=True, slots=True)
class WorldParams:
    """Dynamics parameters. True values for the world, believed values for planning."""

    capacity_ml: float
    q_max_ml_per_day: float
    leakage_frac: float
    leakage_min_frac: float
    leakage_max_frac: float
    restriction_elasticity: float
    district_ids: tuple[str, ...]
    essential_ml: tuple[float, ...]
    discretionary_ml: tuple[float, ...]
    repair_ids: tuple[str, ...]  # last entry is always the emergency repair
    repair_reduction: tuple[float, ...]  # emergency entry is 0: it reverses the failure instead
    repair_cost_usd: tuple[float, ...]
    repair_duration_days: tuple[int, ...]
    repairs_max_concurrent: int
    import_cost_usd_per_ml: float
    import_order_fee_usd: float
    import_lead_time_days: int
    import_max_ml_per_day: float  # effective cap for the configured delivery point
    import_max_days: int
    import_delivery_point: DeliveryPoint
    sat_rate: float
    sat_restriction_penalty: float
    sat_unmet_essential_weight: float
    sat_unmet_discretionary_weight: float

    @classmethod
    def from_config(cls, cfg: WorldConfig, family: ScenarioFamily) -> WorldParams:
        """Nominal (true) parameters for one scenario family."""
        failure = family.pipe_failure
        delivery = family.import_delivery_point or cfg.imports.delivery_point
        return cls(
            capacity_ml=cfg.reservoir.capacity_ml,
            q_max_ml_per_day=cfg.network.q_max_ml_per_day,
            leakage_frac=cfg.network.leakage_frac,
            leakage_min_frac=cfg.network.leakage_min_frac,
            leakage_max_frac=cfg.network.leakage_max_frac,
            restriction_elasticity=cfg.demand.restriction_elasticity,
            district_ids=tuple(d.id for d in cfg.districts),
            essential_ml=tuple(d.essential_ml_per_day for d in cfg.districts),
            discretionary_ml=tuple(d.discretionary_ml_per_day for d in cfg.districts),
            repair_ids=(*(r.id for r in cfg.repairs), EMERGENCY_REPAIR_ID),
            repair_reduction=(*(r.leakage_reduction for r in cfg.repairs), 0.0),
            repair_cost_usd=(
                *(r.cost_usd for r in cfg.repairs),
                failure.emergency_repair_cost_usd if failure else 0.0,
            ),
            repair_duration_days=(
                *(r.duration_days for r in cfg.repairs),
                failure.emergency_repair_duration_days if failure else 1,
            ),
            repairs_max_concurrent=cfg.repairs_max_concurrent,
            import_cost_usd_per_ml=cfg.imports.cost_usd_per_ml,
            import_order_fee_usd=cfg.imports.order_fee_usd,
            import_lead_time_days=cfg.imports.lead_time_days,
            import_max_ml_per_day=cfg.imports.effective_max_ml_per_day(delivery),
            import_max_days=cfg.imports.max_days,
            import_delivery_point=delivery,
            sat_rate=cfg.satisfaction.rate_per_day,
            sat_restriction_penalty=cfg.satisfaction.restriction_penalty_per_level,
            sat_unmet_essential_weight=cfg.satisfaction.unmet_essential_weight,
            sat_unmet_discretionary_weight=cfg.satisfaction.unmet_discretionary_weight,
        )


@dataclass(frozen=True, slots=True)
class RepairState:
    id: str
    status: RepairStatus
    start_day: int | None = None
    finish_day: int | None = None  # first day the repair is in effect; hidden from the planner


@dataclass(frozen=True, slots=True)
class ImportOrder:
    """Water arriving at ``ml_per_day`` on days ``[start_day, end_day)``. Paid when ordered."""

    start_day: int
    end_day: int
    ml_per_day: float
    delivery_point: DeliveryPoint


@dataclass(frozen=True, slots=True)
class PipeFailure:
    """A scheduled network failure (hidden until it happens)."""

    day: int
    leakage_increase: float
    q_max_factor: float


@dataclass(frozen=True, slots=True)
class SimState:
    """Dynamic state at the start of ``day``."""

    day: int
    storage_ml: float
    restriction: int
    priorities: tuple[float, ...]
    budget_usd: float
    spend_usd: float
    repairs: tuple[RepairState, ...]
    imports: tuple[ImportOrder, ...]
    satisfaction: float
    leakage_reduction: float  # sum of completed (non-emergency) repair reductions
    failure_leakage_add: float  # active failure's leakage increase; hidden from the planner
    failure_q_max_factor: float  # active failure's capacity factor; hidden from the planner
    failure_day: int | None  # day a failure began, None if none active

    def repair(self, repair_id: str) -> RepairState | None:
        for r in self.repairs:
            if r.id == repair_id:
                return r
        return None


def leakage_frac(state: SimState, params: WorldParams) -> float:
    """Current leakage fraction, clipped to the configured bounds."""
    lam = params.leakage_frac - state.leakage_reduction + state.failure_leakage_add
    return min(max(lam, params.leakage_min_frac), params.leakage_max_frac)


def initial_state(params: WorldParams, family: ScenarioFamily, cfg: WorldConfig) -> SimState:
    return SimState(
        day=0,
        storage_ml=family.initial_storage_frac * params.capacity_ml,
        restriction=0,
        priorities=tuple(d.priority for d in cfg.districts),
        budget_usd=cfg.budget.initial_usd,
        spend_usd=0.0,
        repairs=tuple(
            RepairState(id=rid, status="locked" if rid == EMERGENCY_REPAIR_ID else "available")
            for rid in params.repair_ids
        ),
        imports=(),
        satisfaction=cfg.satisfaction.initial,
        leakage_reduction=0.0,
        failure_leakage_add=0.0,
        failure_q_max_factor=1.0,
        failure_day=None,
    )


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Everything that happened on one simulated day (true values; world-side only)."""

    day: int
    storage_start_ml: float
    storage_end_ml: float
    inflow_ml: float
    import_reservoir_ml: float
    import_district_ml: float
    import_district_used_ml: float
    import_district_spill_ml: float
    demand_essential_ml: tuple[float, ...]
    demand_discretionary_ml: tuple[float, ...]
    required_withdrawal_ml: float
    withdrawal_ml: float
    delivered_network_ml: float
    leakage_ml: float
    overflow_ml: float
    served_essential_ml: tuple[float, ...]
    served_discretionary_ml: tuple[float, ...]
    unmet_essential_ml: float
    unmet_discretionary_ml: float
    leakage_frac: float
    q_max_ml_per_day: float
    restriction: int
    satisfaction: float
    budget_usd: float
    spend_usd: float
    failure_event: bool
    repairs_completed: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RepairObs:
    """Public view of a repair: no true finish day."""

    id: str
    status: RepairStatus
    start_day: int | None


@dataclass(frozen=True, slots=True)
class Observation:
    """What a policy is allowed to see at the start of ``day`` (SPEC.md §4 rules).

    Contains no true parameters, no exogenous future, no true leakage and no failure
    magnitude. Flows from the previous day are measured with noise.
    """

    day: int
    storage_ml: float
    capacity_ml: float
    restriction: int
    priorities: tuple[float, ...]
    budget_usd: float
    spend_usd: float
    satisfaction: float
    repairs: tuple[RepairObs, ...]
    imports: tuple[ImportOrder, ...]
    failure_active: bool
    failure_day: int | None
    prev_storage_ml: float | None
    prev_inflow_obs_ml: float | None
    prev_metered_delivery_ml: tuple[float, ...] | None
    prev_import_reservoir_ml: float | None
    prev_import_district_used_ml: float | None

    @property
    def storage_frac(self) -> float:
        return self.storage_ml / self.capacity_ml


# --------------------------------------------------------------------------- serialization


def to_jsonable(obj: Any) -> Any:
    """Plain-data form of any dataclass tree (floats keep their exact repr)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, tuple | list):
        items: tuple[Any, ...] | list[Any] = obj  # pyright: ignore[reportUnknownVariableType]
        return [to_jsonable(x) for x in items]
    return obj


def canonical_json(obj: Any) -> bytes:
    """Byte-stable serialization used for deterministic-replay checks."""
    return json.dumps(
        to_jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def state_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()
