"""The decision gate: schema validation, hard constraints, atomic whole-decision apply."""

from __future__ import annotations

import dataclasses

import pytest

from simulation import gate
from simulation.actions import NoChange, OrderImport, SetRestriction, StartRepair
from simulation.config import ScenariosConfig, WorldConfig
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import SimState


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)


def _rejected(state: SimState, raw: list[object], ep: Episode) -> str:
    verdict = gate.check(state, raw, ep.params)  # type: ignore[arg-type]
    assert not verdict.accepted
    assert verdict.state is state  # unchanged: the very same object
    assert verdict.reason
    return verdict.reason


def test_accepts_feasible_decision(ep: Episode) -> None:
    s = ep.initial_state
    verdict = gate.check(
        s, [SetRestriction(level=2), StartRepair(project_id="south_ring")], ep.params
    )
    assert verdict.accepted and verdict.reason is None
    assert verdict.state.restriction == 2
    assert verdict.state.budget_usd < s.budget_usd


def test_accepts_raw_dicts_through_the_same_schema(ep: Episode) -> None:
    verdict = gate.check(ep.initial_state, [{"kind": "set_restriction", "level": 3}], ep.params)
    assert verdict.accepted and verdict.actions == (SetRestriction(level=3),)


@pytest.mark.parametrize(
    "raw",
    [
        {"kind": "set_restriction", "level": 4},  # out-of-range level
        {"kind": "set_restriction", "level": 2, "extra": 1},  # unknown field
        {"kind": "launch_rocket"},  # unknown action
        {"kind": "order_import", "volume_ml": float("nan"), "days": 10},
    ],
)
def test_rejects_schema_violations(ep: Episode, raw: dict[str, object]) -> None:
    assert "schema" in _rejected(ep.initial_state, [raw], ep)


def test_rejects_over_budget(ep: Episode) -> None:
    poor = dataclasses.replace(ep.initial_state, budget_usd=1_000_000.0)
    assert "budget" in _rejected(poor, [StartRepair(project_id="north_trunk")], ep)


def test_rejects_unavailable_repair(ep: Episode) -> None:
    assert "locked" in _rejected(ep.initial_state, [StartRepair(project_id="emergency_main")], ep)
    assert "unknown" in _rejected(ep.initial_state, [StartRepair(project_id="nope")], ep)


def test_rejects_import_over_cap(ep: Episode) -> None:
    cap = ep.params.import_max_ml_per_day
    raw = [OrderImport(volume_ml=cap * 10 * 2, days=10)]
    assert "cap" in _rejected(ep.initial_state, raw, ep)  # type: ignore[arg-type]


def test_rejects_too_many_concurrent_repairs(ep: Episode, world_cfg: WorldConfig) -> None:
    busy = tuple(
        dataclasses.replace(r, status="in_progress", start_day=0)
        if i < world_cfg.repairs_max_concurrent
        else r
        for i, r in enumerate(ep.initial_state.repairs)
    )
    state = dataclasses.replace(ep.initial_state, repairs=busy)
    free = next(r.id for r in busy if r.status == "available" and r.id != "emergency_main")
    assert "concurrency" in _rejected(state, [StartRepair(project_id=free)], ep)


def test_whole_decision_or_nothing(ep: Episode) -> None:
    """A feasible first action is not applied when a later one is rejected."""
    poor = dataclasses.replace(ep.initial_state, budget_usd=1_000_000.0)
    raw = [SetRestriction(level=3), StartRepair(project_id="north_trunk")]
    reason = _rejected(poor, raw, ep)  # type: ignore[arg-type]
    assert reason.startswith("action 1")


def test_no_change_is_always_accepted(ep: Episode) -> None:
    verdict = gate.check(ep.initial_state, [NoChange()], ep.params)
    assert verdict.accepted and verdict.state == ep.initial_state


def test_world_loop_records_rejected_decisions(ep: Episode) -> None:
    class Infeasible:
        def decide(self, obs: object) -> list[object]:
            return [SetRestriction(level=3), StartRepair(project_id="emergency_main")]

    res = run_episode(ep, Infeasible())  # type: ignore[arg-type]
    assert all(r.restriction == 0 for r in res.records)  # nothing applied, ever
    assert all(o.startswith("rejected: action 1") for d in res.decisions for o in d.outcomes)


def test_world_loop_tells_gate_observers_the_verdict(ep: Episode) -> None:
    class Listener:
        def __init__(self) -> None:
            self.verdicts: list[tuple[int, bool, str | None]] = []

        def decide(self, obs: object) -> list[object]:
            return [StartRepair(project_id="emergency_main")]

        def on_gate_verdict(self, day: int, accepted: bool, reason: str | None) -> None:
            self.verdicts.append((day, accepted, reason))

    pol = Listener()
    res = run_episode(ep, pol)  # type: ignore[arg-type]
    assert [d for d, _, _ in pol.verdicts] == [d.day for d in res.decisions]
    assert all(not ok and r and "locked" in r for _, ok, r in pol.verdicts)
