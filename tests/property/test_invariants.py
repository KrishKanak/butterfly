"""Property tests for every SPEC.md §6.5 invariant, over arbitrary valid configurations,
states, exogenous inputs and action sequences (including invalid actions), in both
import delivery modes."""

from __future__ import annotations

import dataclasses
import inspect
import math
import typing
from collections.abc import Iterator
from dataclasses import dataclass

from hypothesis import given
from hypothesis import strategies as st

from agents.baselines import RuleController, public_repair_catalog
from simulation.actions import Applied, ApplyResult, Rejected, apply_action
from simulation.config import load_agent
from simulation.engine import step
from simulation.forecast import sample_forecast
from simulation.mismatch import belief_state
from simulation.observe import observe
from simulation.rollout import rollout
from simulation.runner import Episode, make_episode
from simulation.scenarios import Exogenous
from simulation.state import (
    PipeFailure,
    SimState,
    StepRecord,
    WorldParams,
    canonical_json,
    leakage_frac,
)
from tests.strategies import SCENARIOS, WORLD, Day, scenario_st

AGENT = load_agent()

REL = 1e-9


def close(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= REL * max(1.0, scale)


@dataclass(frozen=True)
class Transition:
    before: SimState
    results: tuple[ApplyResult, ...]
    after_actions: SimState
    record: StepRecord
    after: SimState


def simulate(
    params: WorldParams, state: SimState, days: list[Day], failure: PipeFailure | None
) -> Iterator[Transition]:
    for d in days:
        before = state
        results: list[ApplyResult] = []
        for a in d.actions:
            r = apply_action(state, a, params)
            results.append(r)
            state = r.state
        after_actions = state
        state, rec = step(state, params, d.inflow_ml, d.demand_mult, failure)
        yield Transition(before, tuple(results), after_actions, rec, state)


Scenario = tuple[WorldParams, SimState, list[Day], PipeFailure | None]


@given(scenario_st())
def test_storage_within_bounds(sc: Scenario) -> None:
    params = sc[0]
    for t in simulate(*sc):
        assert 0.0 <= t.after.storage_ml <= params.capacity_ml


@given(scenario_st())
def test_water_conservation(sc: Scenario) -> None:
    for t in simulate(*sc):
        r = t.record
        scale = r.storage_start_ml + r.inflow_ml + r.import_reservoir_ml
        lhs = r.storage_end_ml - r.storage_start_ml
        rhs = r.inflow_ml + r.import_reservoir_ml - r.withdrawal_ml - r.overflow_ml
        assert close(lhs, rhs, scale)
        assert r.overflow_ml >= 0.0
        # withdrawal splits into delivery and leakage
        assert close(r.withdrawal_ml, r.delivered_network_ml + r.leakage_ml, r.withdrawal_ml)
        # district-mode imports are either used or spilled; never created or lost
        assert close(
            r.import_district_ml,
            r.import_district_used_ml + r.import_district_spill_ml,
            r.import_district_ml,
        )
        assert r.import_district_spill_ml >= 0.0


@given(scenario_st())
def test_delivery_bounded_by_demand_and_capacity(sc: Scenario) -> None:
    for t in simulate(*sc):
        r = t.record
        demand = math.fsum(r.demand_essential_ml) + math.fsum(r.demand_discretionary_ml)
        served = math.fsum(r.served_essential_ml) + math.fsum(r.served_discretionary_ml)
        supply = r.delivered_network_ml + r.import_district_used_ml
        assert r.withdrawal_ml <= r.q_max_ml_per_day
        assert r.delivered_network_ml <= r.q_max_ml_per_day
        assert served <= demand * (1 + REL) + REL
        assert close(served, min(supply, demand), demand)
        for sv, dm in zip(r.served_essential_ml, r.demand_essential_ml, strict=True):
            assert 0.0 <= sv <= dm
        for sv, dm in zip(r.served_discretionary_ml, r.demand_discretionary_ml, strict=True):
            assert 0.0 <= sv <= dm


@given(scenario_st())
def test_essential_served_before_discretionary(sc: Scenario) -> None:
    for t in simulate(*sc):
        r = t.record
        if any(v > 0.0 for v in r.served_discretionary_ml):
            assert r.served_essential_ml == r.demand_essential_ml


@given(scenario_st())
def test_budget_never_negative_and_money_conserved(sc: Scenario) -> None:
    start = sc[1]
    total = start.budget_usd + start.spend_usd
    for t in simulate(*sc):
        for s in (t.after_actions, t.after):
            assert s.budget_usd >= 0.0
            assert close(s.budget_usd + s.spend_usd, total, total)


@given(scenario_st())
def test_rejected_actions_leave_state_unchanged(sc: Scenario) -> None:
    params, state, days, _ = sc
    for d in days:
        for a in d.actions:
            before = canonical_json(state)
            r = apply_action(state, a, params)
            if isinstance(r, Rejected):
                assert r.state is state
                assert canonical_json(r.state) == before
            state = r.state


@given(scenario_st())
def test_deterministic_replay_byte_identical(sc: Scenario) -> None:
    run1 = [canonical_json((t.after, t.record)) for t in simulate(*sc)]
    run2 = [canonical_json((t.after, t.record)) for t in simulate(*sc)]
    assert run1 == run2


@given(scenario_st())
def test_step_and_actions_never_mutate_inputs(sc: Scenario) -> None:
    params, _, _, failure = sc
    for t in simulate(*sc):
        snap = canonical_json(t.before)
        for a_result in t.results:
            assert isinstance(a_result, Applied | Rejected)
        step(t.after_actions, params, 1.0, 1.0, failure)
        assert canonical_json(t.before) == snap


@given(scenario_st())
def test_leakage_and_satisfaction_bounded(sc: Scenario) -> None:
    params = sc[0]
    for t in simulate(*sc):
        assert params.leakage_min_frac <= leakage_frac(t.after, params) <= params.leakage_max_frac
        assert 0.0 <= t.after.satisfaction <= 1.0


# --------------------------------------------------------------------------- isolation


@st.composite
def episode_st(draw: st.DrawFn) -> Episode:
    return make_episode(
        WORLD,
        SCENARIOS,
        draw(st.sampled_from(sorted(SCENARIOS.families))),
        draw(st.sampled_from(sorted(SCENARIOS.mismatch_levels))),
        draw(st.integers(0, 2**31 - 1)),
    )


@given(episode_st(), st.integers(0, 20))
def test_rollout_never_mutates_snapshot(ep: Episode, days: int) -> None:
    state = ep.initial_state
    obs = observe(state, ep.params.capacity_ml, None, ep.noise)
    snap_state, snap_obs = canonical_json(state), canonical_json(obs)
    rollout(obs, ep.planning_model, [50.0] * days, [1.0] * days)
    assert canonical_json(state) == snap_state
    assert canonical_json(obs) == snap_obs


@given(
    episode_st(),
    st.floats(0.0, 0.5, allow_nan=False),
    st.floats(0.05, 1.0, allow_nan=False),
    st.integers(0, 60),
)
def test_planning_rollouts_never_read_hidden_state(
    ep: Episode, hidden_leak: float, hidden_q: float, hidden_finish: int
) -> None:
    """Changing only hidden world fields changes neither the observation nor any rollout."""
    base = ep.initial_state
    repairs = tuple(
        dataclasses.replace(r, finish_day=hidden_finish) if r.status == "in_progress" else r
        for r in base.repairs
    )
    tampered = dataclasses.replace(
        base,
        failure_leakage_add=hidden_leak,
        failure_q_max_factor=hidden_q,
        repairs=repairs,
    )
    tampered_params = dataclasses.replace(ep.params, leakage_frac=0.5, restriction_elasticity=0.1)
    obs_a = observe(base, ep.params.capacity_ml, None, ep.noise)
    obs_b = observe(tampered, tampered_params.capacity_ml, None, ep.noise)
    assert obs_a == obs_b
    fc = sample_forecast(ep.forecast_model, ep.seed, obs_a, 50.0, 10, 3)
    assert fc == sample_forecast(ep.forecast_model, ep.seed, obs_b, 50.0, 10, 3)
    ra = rollout(obs_a, ep.planning_model, fc.inflow_ml[0], fc.demand_mult[0])
    rb = rollout(obs_b, ep.planning_model, fc.inflow_ml[0], fc.demand_mult[0])
    assert canonical_json(ra.records) == canonical_json(rb.records)
    # the reactive base policy only ever sees the rollout's simulated observations
    base = RuleController(
        AGENT.rule_controller,
        public_repair_catalog(WORLD),
        WORLD.budget.initial_usd,
        WORLD.repairs_max_concurrent,
    )
    fail = fc.failures[0]
    rc = rollout(
        obs_a, ep.planning_model, fc.inflow_ml[0], fc.demand_mult[0], None, fail, base, WORLD
    )
    rd = rollout(
        obs_b, ep.planning_model, fc.inflow_ml[0], fc.demand_mult[0], None, fail, base, WORLD
    )
    assert canonical_json(rc.records) == canonical_json(rd.records)
    assert canonical_json(rc.base_decisions) == canonical_json(rd.base_decisions)


def test_planner_entry_points_cannot_receive_hidden_types() -> None:
    """Structural guard: no planner-side function accepts world-only types."""
    forbidden = {Episode, Exogenous, SimState, StepRecord}
    for fn in (rollout, sample_forecast, belief_state):
        hints = typing.get_type_hints(fn)
        for name in inspect.signature(fn).parameters:
            hint = hints[name]
            args = set(typing.get_args(hint)) | {hint}
            assert not (args & forbidden), f"{fn.__name__}({name}) accepts hidden type {hint}"
