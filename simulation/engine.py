"""Daily water-balance step (SPEC.md §6.2).

``step`` is pure: given a state, parameters and one day of exogenous inputs it returns
the next state and a record of the day. The authoritative world and the agent's planning
model run this same function; they differ only in the parameters and inputs they pass.

Order within a day:
  1. scheduled failure (if any) takes effect;
  2. demand: essential unaffected by restrictions, discretionary scaled by (1 - eps*r/3),
     both scaled by the demand multiplier;
  3. imports arriving today: reservoir-mode water enters storage, district-mode water
     goes straight to districts (no network, no leakage) and any surplus is spilled;
  4. withdrawal W = min(W*, Q_max, S + I + M_res) with W* = remaining demand / (1 - lambda);
  5. delivery D' = W (1 - lambda), leakage L = W lambda;
  6. allocation: essential across districts first, then discretionary, each by capped
     proportional water-filling with weights demand_k * priority_k;
  7. storage S' = min(C, S + I + M_res - W), overflow O = the excess;
  8. repairs whose finish day is tomorrow complete (effect from tomorrow);
  9. satisfaction moves a fixed fraction toward a bounded target.
"""

from __future__ import annotations

import dataclasses
import math

from simulation.config import EMERGENCY_REPAIR_ID
from simulation.state import (
    ImportOrder,
    PipeFailure,
    RepairState,
    SimState,
    StepRecord,
    WorldParams,
    leakage_frac,
)


def waterfill(
    amount: float, demands: tuple[float, ...], priorities: tuple[float, ...]
) -> list[float]:
    """Split ``amount`` across demands proportionally to demand * priority, capped at demand.

    Water a capped district cannot use is redistributed to the others. If ``amount``
    covers everything, every demand is served exactly.
    """
    n = len(demands)
    if amount >= math.fsum(demands):
        return list(demands)
    alloc = [0.0] * n
    remaining = max(amount, 0.0)
    active = [i for i in range(n) if demands[i] > 0.0]
    while remaining > 0.0 and active:
        wsum = math.fsum(demands[i] * priorities[i] for i in active)
        next_active: list[int] = []
        given = 0.0
        for i in active:
            need = demands[i] - alloc[i]
            share = remaining * demands[i] * priorities[i] / wsum
            if share >= need:
                alloc[i] = demands[i]
                given += need
            else:
                alloc[i] += share
                given += share
                next_active.append(i)
        if len(next_active) == len(active):
            break  # nobody capped: the proportional split used all remaining water
        remaining -= given
        active = next_active
    return alloc


def import_arrivals(imports: tuple[ImportOrder, ...], day: int) -> tuple[float, float]:
    """(reservoir_ml, district_ml) arriving on ``day``."""
    res = 0.0
    dist = 0.0
    for o in imports:
        if o.start_day <= day < o.end_day:
            if o.delivery_point == "reservoir":
                res += o.ml_per_day
            else:
                dist += o.ml_per_day
    return res, dist


def step(
    state: SimState,
    params: WorldParams,
    inflow_ml: float,
    demand_mult: float,
    failure: PipeFailure | None = None,
) -> tuple[SimState, StepRecord]:
    """Advance one day. Pure: ``state`` is never modified."""
    day = state.day

    # 1. scheduled failure
    failure_event = failure is not None and failure.day == day and state.failure_day is None
    if failure_event:
        assert failure is not None
        em_idx = params.repair_ids.index(EMERGENCY_REPAIR_ID)
        repairs = tuple(
            RepairState(r.id, "available") if i == em_idx else r
            for i, r in enumerate(state.repairs)
        )
        state = dataclasses.replace(
            state,
            failure_leakage_add=failure.leakage_increase,
            failure_q_max_factor=failure.q_max_factor,
            failure_day=day,
            repairs=repairs,
        )
    lam = leakage_frac(state, params)
    q_max = params.q_max_ml_per_day * state.failure_q_max_factor

    # 2. demand
    restriction_factor = 1.0 - params.restriction_elasticity * state.restriction / 3.0
    ess = tuple(e * demand_mult for e in params.essential_ml)
    disc = tuple(g * restriction_factor * demand_mult for g in params.discretionary_ml)
    # discretionary demand removed by restrictions (not a shortfall, but scored as a cost)
    curtailed = (1.0 - restriction_factor) * demand_mult * math.fsum(params.discretionary_ml)
    total_demand = math.fsum(ess) + math.fsum(disc)

    # 3. imports
    m_res, m_dist = import_arrivals(state.imports, day)
    m_dist_used = min(m_dist, total_demand)
    m_dist_spill = m_dist - m_dist_used

    # 4-5. withdrawal, delivery, leakage
    network_need = total_demand - m_dist_used
    required_w = network_need / (1.0 - lam)
    available = state.storage_ml + inflow_ml + m_res
    withdrawal = min(required_w, q_max, available)
    delivered = withdrawal * (1.0 - lam)
    leakage = withdrawal - delivered

    # 6. allocation: essential first, then discretionary
    supply = delivered + m_dist_used
    served_e = waterfill(supply, ess, state.priorities)
    essential_met = served_e == list(ess)  # waterfill returns demands exactly when covered
    leftover = max(supply - math.fsum(ess), 0.0) if essential_met else 0.0
    served_d = waterfill(leftover, disc, state.priorities)
    unmet_e = math.fsum(ess) - math.fsum(served_e)
    unmet_d = math.fsum(disc) - math.fsum(served_d)

    # 7. storage (raw >= 0 exactly because withdrawal <= available)
    raw = available - withdrawal
    if raw > params.capacity_ml:
        overflow = raw - params.capacity_ml
        storage_next = params.capacity_ml
    else:
        overflow = 0.0
        storage_next = raw

    # 8. repairs completing; effect starts tomorrow
    completed: list[str] = []
    new_repairs: list[RepairState] = []
    reduction = state.leakage_reduction
    fail_add = state.failure_leakage_add
    fail_q = state.failure_q_max_factor
    fail_day = state.failure_day
    for i, r in enumerate(state.repairs):
        if r.status == "in_progress" and r.finish_day is not None and r.finish_day <= day + 1:
            completed.append(r.id)
            new_repairs.append(dataclasses.replace(r, status="done"))
            if r.id == EMERGENCY_REPAIR_ID:
                fail_add, fail_q, fail_day = 0.0, 1.0, None
            else:
                reduction += params.repair_reduction[i]
        else:
            new_repairs.append(r)

    # 9. satisfaction
    tot_e = math.fsum(ess)
    tot_d = math.fsum(disc)
    unmet_e_frac = unmet_e / tot_e if tot_e > 0 else 0.0
    unmet_d_frac = unmet_d / tot_d if tot_d > 0 else 0.0
    target = 1.0 - (
        params.sat_restriction_penalty * state.restriction
        + params.sat_unmet_essential_weight * unmet_e_frac
        + params.sat_unmet_discretionary_weight * unmet_d_frac
    )
    target = min(max(target, 0.0), 1.0)
    sat = state.satisfaction + params.sat_rate * (target - state.satisfaction)
    sat = min(max(sat, 0.0), 1.0)

    next_state = dataclasses.replace(
        state,
        day=day + 1,
        storage_ml=storage_next,
        repairs=tuple(new_repairs),
        imports=tuple(o for o in state.imports if o.end_day > day + 1),
        satisfaction=sat,
        leakage_reduction=reduction,
        failure_leakage_add=fail_add,
        failure_q_max_factor=fail_q,
        failure_day=fail_day,
    )
    record = StepRecord(
        day=day,
        storage_start_ml=state.storage_ml,
        storage_end_ml=storage_next,
        inflow_ml=inflow_ml,
        import_reservoir_ml=m_res,
        import_district_ml=m_dist,
        import_district_used_ml=m_dist_used,
        import_district_spill_ml=m_dist_spill,
        demand_essential_ml=ess,
        demand_discretionary_ml=disc,
        required_withdrawal_ml=required_w,
        withdrawal_ml=withdrawal,
        delivered_network_ml=delivered,
        leakage_ml=leakage,
        overflow_ml=overflow,
        served_essential_ml=tuple(served_e),
        served_discretionary_ml=tuple(served_d),
        unmet_essential_ml=unmet_e,
        unmet_discretionary_ml=unmet_d,
        curtailed_discretionary_ml=curtailed,
        leakage_frac=lam,
        q_max_ml_per_day=q_max,
        restriction=state.restriction,
        satisfaction=sat,
        budget_usd=state.budget_usd,
        spend_usd=state.spend_usd,
        failure_event=failure_event,
        repairs_completed=tuple(completed),
    )
    return next_state, record
