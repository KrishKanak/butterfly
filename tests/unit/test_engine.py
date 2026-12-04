from __future__ import annotations

import dataclasses
import math

import pytest

from simulation.actions import OrderImport, SetRestriction, StartRepair, apply_action
from simulation.config import ScenariosConfig, WorldConfig
from simulation.engine import step, waterfill
from simulation.state import PipeFailure, SimState, WorldParams, initial_state, leakage_frac


@pytest.fixture
def setup(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> tuple[WorldParams, SimState]:
    fam = scenarios_cfg.families["drought"]  # reservoir delivery (district tests override)
    params = WorldParams.from_config(world_cfg, fam)
    return params, dataclasses.replace(initial_state(params, fam, world_cfg), storage_ml=6000.0)


# ---------------------------------------------------------------- allocation


def test_waterfill_covers_all_demand_exactly() -> None:
    assert waterfill(100.0, (10.0, 20.0), (1.0, 5.0)) == [10.0, 20.0]


def test_waterfill_equal_priority_gives_equal_fill_fraction() -> None:
    alloc = waterfill(15.0, (10.0, 20.0), (1.0, 1.0))
    assert alloc == pytest.approx([5.0, 10.0])


def test_waterfill_priority_tilts_and_redistributes() -> None:
    # weights 10*3=30 vs 20*1=20: shares 6 and 4 of 10
    assert waterfill(10.0, (10.0, 20.0), (3.0, 1.0)) == pytest.approx([6.0, 4.0])
    # high priority would get 0.9*25=22.5 > 10: capped at 10, rest goes to the other
    alloc = waterfill(25.0, (10.0, 20.0), (18.0, 1.0))
    assert alloc == pytest.approx([10.0, 15.0])
    assert math.fsum(alloc) == pytest.approx(25.0)


def test_waterfill_zero_and_empty_demands() -> None:
    assert waterfill(0.0, (5.0, 5.0), (1.0, 1.0)) == [0.0, 0.0]
    assert waterfill(3.0, (0.0, 6.0), (1.0, 1.0)) == pytest.approx([0.0, 3.0])


# ---------------------------------------------------------------- water balance


def test_hand_computed_day(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    nxt, r = step(s, params, inflow_ml=40.0, demand_mult=1.0)
    ess = 13.2 + 10.0 + 14.4 + 10.0
    disc = 15.6 + 14.0 + 8.0 + 12.0
    w = (ess + disc) / (1 - 0.22)
    assert math.fsum(r.demand_essential_ml) == pytest.approx(ess)
    assert math.fsum(r.demand_discretionary_ml) == pytest.approx(disc)
    assert r.withdrawal_ml == pytest.approx(w)
    assert r.delivered_network_ml == pytest.approx(ess + disc)
    assert r.leakage_ml == pytest.approx(0.22 * w)
    assert nxt.storage_ml == pytest.approx(6000.0 + 40.0 - w)
    assert r.unmet_essential_ml == pytest.approx(0.0, abs=1e-9)
    assert nxt.day == 1


def test_qmax_binds(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    _, r = step(s, dataclasses.replace(params, q_max_ml_per_day=50.0), 0.0, 1.0)
    assert r.withdrawal_ml == 50.0
    assert r.delivered_network_ml == pytest.approx(50.0 * 0.78)
    # 39 ML delivered < 47.6 ML essential: essential is short, discretionary gets nothing
    assert r.unmet_essential_ml == pytest.approx(47.6 - 39.0)
    assert all(v == 0.0 for v in r.served_discretionary_ml)


def test_empty_reservoir_shorts_essential(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    _, r = step(dataclasses.replace(s, storage_ml=0.0), params, inflow_ml=20.0, demand_mult=1.0)
    assert r.withdrawal_ml == 20.0
    assert r.unmet_essential_ml > 0
    assert all(v == 0.0 for v in r.served_discretionary_ml)


def test_overflow(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    full = dataclasses.replace(s, storage_ml=params.capacity_ml)
    nxt, r = step(full, params, inflow_ml=500.0, demand_mult=1.0)
    assert nxt.storage_ml == params.capacity_ml
    assert r.overflow_ml == pytest.approx(500.0 - r.withdrawal_ml)


def test_restriction_reduces_only_discretionary(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    _, r0 = step(s, params, 40.0, 1.0)
    s3 = apply_action(s, SetRestriction(level=3), params).state
    _, r3 = step(s3, params, 40.0, 1.0)
    assert r3.demand_essential_ml == r0.demand_essential_ml
    factor = 1 - params.restriction_elasticity
    assert math.fsum(r3.demand_discretionary_ml) == pytest.approx(
        factor * math.fsum(r0.demand_discretionary_ml)
    )


def test_repair_completes_after_duration_and_floors(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = apply_action(s, StartRepair(project_id="pressure_mgmt"), params).state
    lams: list[float] = []
    for _ in range(8):
        lams.append(leakage_frac(s, params))
        s, _ = step(s, params, 40.0, 1.0)
    assert lams[:7] == [0.22] * 7  # in effect from day 7
    assert lams[7] == pytest.approx(0.19)
    huge = dataclasses.replace(s, leakage_reduction=1.0)
    assert leakage_frac(huge, params) == params.leakage_min_frac


def test_import_arrives_after_lead_time(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = apply_action(s, OrderImport(volume_ml=40.0, days=2), params).state
    arrivals: list[float] = []
    for _ in range(6):
        s, r = step(s, params, 40.0, 1.0)
        arrivals.append(r.import_reservoir_ml)
    assert arrivals == [0.0, 0.0, 0.0, 20.0, 20.0, 0.0]
    assert s.imports == ()


def test_district_import_bypasses_reservoir(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    dist = dataclasses.replace(params, import_delivery_point="district", import_lead_time_days=0)
    s = apply_action(s, OrderImport(volume_ml=20.0, days=1), dist).state
    nxt, r = step(s, dist, 40.0, 1.0)
    assert r.import_reservoir_ml == 0.0
    assert r.import_district_used_ml == 20.0
    demand = math.fsum(r.demand_essential_ml) + math.fsum(r.demand_discretionary_ml)
    assert r.withdrawal_ml == pytest.approx((demand - 20.0) / 0.78)
    assert nxt.storage_ml == pytest.approx(6000.0 + 40.0 - r.withdrawal_ml)


def test_district_import_surplus_is_spilled(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    dist = dataclasses.replace(params, import_delivery_point="district", import_lead_time_days=0)
    s = apply_action(s, OrderImport(volume_ml=20.0, days=1), dist).state
    _, r = step(s, dist, 40.0, demand_mult=0.1)  # demand ~9.7 ML < 20 ML import
    assert r.withdrawal_ml == 0.0
    assert r.import_district_spill_ml == pytest.approx(20.0 - r.import_district_used_ml)
    assert r.unmet_essential_ml == pytest.approx(0.0, abs=1e-9)


def test_failure_applies_on_scheduled_day_and_emergency_repair_reverts(
    setup: tuple[WorldParams, SimState],
) -> None:
    params, s = setup
    fail = PipeFailure(day=2, leakage_increase=0.1, q_max_factor=0.5)
    for _ in range(2):
        s, r = step(s, params, 40.0, 1.0, fail)
        assert not r.failure_event
    s, r = step(s, params, 40.0, 1.0, fail)
    assert r.failure_event and r.leakage_frac == pytest.approx(0.32)
    assert r.q_max_ml_per_day == pytest.approx(75.0)
    em = s.repair("emergency_main")
    assert em is not None and em.status == "available"
    s = apply_action(s, StartRepair(project_id="emergency_main"), params).state
    for _ in range(params.repair_duration_days[-1]):
        s, r = step(s, params, 40.0, 1.0, fail)
        assert not r.failure_event  # never re-triggers
    assert leakage_frac(s, params) == pytest.approx(0.22)
    assert s.failure_q_max_factor == 1.0 and s.failure_day is None


def test_satisfaction_moves_toward_target(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = dataclasses.replace(s, satisfaction=1.0, restriction=3)
    nxt, _ = step(s, params, 40.0, 1.0)
    target = 1.0 - 3 * params.sat_restriction_penalty
    assert nxt.satisfaction == pytest.approx(1.0 + params.sat_rate * (target - 1.0))


def test_curtailed_discretionary_recorded(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    _, r0 = step(s, params, 40.0, 1.2)
    assert r0.curtailed_discretionary_ml == 0.0
    s3 = dataclasses.replace(s, restriction=3)
    _, r3 = step(s3, params, 40.0, 1.2)
    full = 1.2 * sum(params.discretionary_ml)
    assert r3.curtailed_discretionary_ml == pytest.approx(params.restriction_elasticity * full)
    # curtailed + remaining discretionary demand = unrestricted discretionary demand
    assert r3.curtailed_discretionary_ml + sum(r3.demand_discretionary_ml) == pytest.approx(full)
