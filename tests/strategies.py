"""Hypothesis strategies over valid parameters, states, exogenous days and actions.

Action strategies deliberately include invalid actions (unknown ids, unaffordable or
over-cap imports, incomplete priority maps) so rejection paths are exercised too.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from hypothesis import strategies as st

from simulation.actions import (
    Action,
    NoChange,
    OrderImport,
    SetDistrictPriority,
    SetRestriction,
    StartRepair,
)
from simulation.config import load_scenarios, load_world
from simulation.state import PipeFailure, SimState, WorldParams, initial_state

WORLD = load_world()
SCENARIOS = load_scenarios()
FAMILY = SCENARIOS.families["combined"]  # has both a surge and a failure
NOMINAL = WorldParams.from_config(WORLD, FAMILY)


def fl(lo: float, hi: float) -> st.SearchStrategy[float]:
    """Finite floats in [lo, hi]."""
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


@st.composite
def params_st(draw: st.DrawFn) -> WorldParams:
    lam_min = draw(fl(0.0, 0.3))
    lam_max = draw(fl(lam_min, 0.95))
    lam = draw(fl(lam_min, lam_max))
    return dataclasses.replace(
        NOMINAL,
        capacity_ml=draw(fl(1.0, 50_000.0)),
        q_max_ml_per_day=draw(fl(0.1, 500.0)),
        leakage_frac=lam,
        leakage_min_frac=lam_min,
        leakage_max_frac=lam_max,
        restriction_elasticity=draw(fl(0.0, 1.0)),
        import_delivery_point=draw(st.sampled_from(["reservoir", "district"])),
        import_max_ml_per_day=draw(fl(0.1, 200.0)),
        import_lead_time_days=draw(st.integers(0, 5)),
    )


@st.composite
def state_st(draw: st.DrawFn, params: WorldParams) -> SimState:
    base = initial_state(params, FAMILY, WORLD)
    n = len(params.district_ids)
    return dataclasses.replace(
        base,
        storage_ml=draw(fl(0.0, params.capacity_ml)),
        restriction=draw(st.integers(0, 3)),
        priorities=tuple(draw(st.lists(fl(0.1, 10.0), min_size=n, max_size=n))),
        budget_usd=draw(fl(0.0, 2e7)),
        satisfaction=draw(fl(0.0, 1.0)),
    )


def action_st(params: WorldParams) -> st.SearchStrategy[Action]:
    ids = params.district_ids
    full_weights = st.fixed_dictionaries({d: fl(0.1, 10.0) for d in ids})
    partial_weights = st.dictionaries(st.sampled_from([*ids, "nowhere"]), fl(0.1, 10.0), min_size=1)
    return st.one_of(
        st.just(NoChange()),
        st.integers(0, 3).map(lambda lv: SetRestriction(level=lv)),
        st.one_of(full_weights, partial_weights).map(lambda w: SetDistrictPriority(weights=w)),
        st.sampled_from([*params.repair_ids, "bogus"]).map(lambda p: StartRepair(project_id=p)),
        st.builds(
            OrderImport,
            volume_ml=fl(0.01, 5_000.0),
            days=st.integers(1, 40),
        ),
    )


@dataclass(frozen=True)
class Day:
    inflow_ml: float
    demand_mult: float
    actions: tuple[Action, ...]


@st.composite
def scenario_st(
    draw: st.DrawFn, max_days: int = 25
) -> tuple[WorldParams, SimState, list[Day], PipeFailure | None]:
    params = draw(params_st())
    state = draw(state_st(params))
    days = draw(
        st.lists(
            st.builds(
                Day,
                inflow_ml=fl(0.0, 2_000.0),
                demand_mult=fl(0.0, 3.0),
                actions=st.lists(action_st(params), max_size=3).map(tuple),
            ),
            min_size=1,
            max_size=max_days,
        )
    )
    failure = draw(
        st.none()
        | st.builds(
            PipeFailure,
            day=st.integers(0, max_days),
            leakage_increase=fl(0.0, 0.5),
            q_max_factor=fl(0.05, 1.0),
        )
    )
    return params, state, days, failure
