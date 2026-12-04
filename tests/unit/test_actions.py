from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError

from simulation.actions import (
    ACTION_ADAPTER,
    Applied,
    NoChange,
    OrderImport,
    Rejected,
    SetDistrictPriority,
    SetRestriction,
    StartRepair,
    apply_action,
    import_cost_usd,
)
from simulation.config import ScenariosConfig, WorldConfig
from simulation.state import SimState, WorldParams, initial_state


@pytest.fixture
def setup(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> tuple[WorldParams, SimState]:
    fam = scenarios_cfg.families["drought"]  # reservoir delivery: the 30 ML/day cap applies
    params = WorldParams.from_config(world_cfg, fam)
    return params, initial_state(params, fam, world_cfg)


def test_schema_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        SetRestriction(level=4)
    with pytest.raises(ValidationError):
        OrderImport(volume_ml=-1.0, days=3)
    with pytest.raises(ValidationError):
        OrderImport(volume_ml=10.0, days=0)
    with pytest.raises(ValidationError):
        SetDistrictPriority(weights={"central": 0.0})
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"kind": "build_dam"})


def test_discriminated_union_parses() -> None:
    a = ACTION_ADAPTER.validate_python({"kind": "start_repair", "project_id": "south_ring"})
    assert a == StartRepair(project_id="south_ring")


def test_no_change_is_identity(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    r = apply_action(s, NoChange(), params)
    assert isinstance(r, Applied) and r.state is s


def test_set_restriction(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    r = apply_action(s, SetRestriction(level=2), params)
    assert isinstance(r, Applied) and r.state.restriction == 2


def test_priority_requires_every_district(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    r = apply_action(s, SetDistrictPriority(weights={"central": 2.0}), params)
    assert isinstance(r, Rejected) and r.state is s
    full = {d: 1.5 for d in params.district_ids}
    ok = apply_action(s, SetDistrictPriority(weights=full), params)
    assert isinstance(ok, Applied) and ok.state.priorities == (1.5,) * 4


def test_repair_starts_and_charges(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    r = apply_action(s, StartRepair(project_id="pressure_mgmt"), params)
    assert isinstance(r, Applied)
    rep = r.state.repair("pressure_mgmt")
    assert rep is not None and rep.status == "in_progress" and rep.finish_day == 7
    assert r.state.budget_usd == s.budget_usd - 1_200_000.0
    assert r.state.spend_usd == 1_200_000.0


@pytest.mark.parametrize("pid", ["bogus", "emergency_main"])  # unknown; locked before failure
def test_repair_unknown_or_locked_rejected(setup: tuple[WorldParams, SimState], pid: str) -> None:
    params, s = setup
    r = apply_action(s, StartRepair(project_id=pid), params)
    assert isinstance(r, Rejected) and r.state is s


def test_repair_already_started_rejected(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = apply_action(s, StartRepair(project_id="south_ring"), params).state
    r = apply_action(s, StartRepair(project_id="south_ring"), params)
    assert isinstance(r, Rejected)


def test_repair_concurrency_limit(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = apply_action(s, StartRepair(project_id="pressure_mgmt"), params).state
    s = apply_action(s, StartRepair(project_id="south_ring"), params).state
    r = apply_action(s, StartRepair(project_id="north_trunk"), params)
    assert isinstance(r, Rejected) and "concurrency" in r.reason


def test_repair_over_budget(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    poor = dataclasses.replace(s, budget_usd=1_000.0)
    r = apply_action(poor, StartRepair(project_id="pressure_mgmt"), params)
    assert isinstance(r, Rejected) and "budget" in r.reason


def test_import_schedules_after_lead_time(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    r = apply_action(s, OrderImport(volume_ml=100.0, days=5), params)
    assert isinstance(r, Applied)
    (order,) = r.state.imports
    assert (order.start_day, order.end_day, order.ml_per_day) == (3, 8, 20.0)
    assert r.cost_usd == import_cost_usd(100.0, params) == 50_000.0 + 250_000.0


def test_import_rejections(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    over_cap = apply_action(s, OrderImport(volume_ml=31.0, days=1), params)
    too_long = apply_action(s, OrderImport(volume_ml=31.0, days=31), params)
    poor = dataclasses.replace(s, budget_usd=10.0)
    broke = apply_action(poor, OrderImport(volume_ml=1.0, days=1), params)
    for r, base in ((over_cap, s), (too_long, s), (broke, poor)):
        assert isinstance(r, Rejected) and r.state is base


def test_import_combined_cap_across_orders(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    s = apply_action(s, OrderImport(volume_ml=200.0, days=10), params).state  # 20 ML/day
    r = apply_action(s, OrderImport(volume_ml=110.0, days=10), params)  # +11 > 30 cap
    assert isinstance(r, Rejected)
    ok = apply_action(s, OrderImport(volume_ml=100.0, days=10), params)  # +10 == cap
    assert isinstance(ok, Applied)


def test_district_mode_uses_district_cap(setup: tuple[WorldParams, SimState]) -> None:
    params, s = setup
    dist = dataclasses.replace(params, import_delivery_point="district", import_max_ml_per_day=20.0)
    assert isinstance(apply_action(s, OrderImport(volume_ml=25.0, days=1), dist), Rejected)
    r = apply_action(s, OrderImport(volume_ml=20.0, days=1), dist)
    assert isinstance(r, Applied) and r.state.imports[0].delivery_point == "district"
