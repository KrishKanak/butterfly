"""The prompt-rounding detector (scripts/check_prompt_rounding.py) on hand-built outputs."""

from __future__ import annotations

from typing import Any

from scripts.check_prompt_rounding import (
    check_actions,
    check_compare,
    check_forecast,
    check_observation,
    max_errors,
    rendered,
)


def _row(plan_id: str, mean: float, diff: float, se: float | None) -> dict[str, Any]:
    return {
        "rank": 0,
        "plan_id": plan_id,
        "mean_shared": mean,
        "mean_all": mean,
        "p90_shared": 0.2,
        "diff_vs_best": diff,
        "diff_se": se,
        "unmet_essential_ml": 0.0,
        "spend_usd": 0.0,
    }


def test_rendered_matches_four_significant_digits() -> None:
    assert rendered(0.153123, 4) == 0.1531
    assert rendered(10004.4, 4) == 10000.0
    assert rendered(3e-05, 4) == 3e-05


def test_compare_ties_and_significance_flips() -> None:
    out = {
        "rows": [
            _row("a", 0.15312, 0.0, None),
            _row("b", 0.15314, 0.00002, 0.00001),  # ties with a on mean when rendered
            _row("c", 0.2, 0.020004, 0.0100015),  # 2.0001 se; renders as exactly 2 se
        ]
    }
    found = check_compare(out, 4)
    kinds = {(f.kind, f.field) for f in found}
    assert ("tie", "mean_shared") in kinds
    assert ("significance", "diff_vs_best>2*diff_se") in kinds
    assert not check_compare({"rows": [_row("a", 0.1, 0.0, None), _row("b", 0.2, 0.1, 0.01)]}, 4)


def test_affordability_flip_when_budget_and_cost_round_together() -> None:
    out = {
        "budget_usd": 1_234_449.0,
        "repairs": [{"id": "r", "cost_usd": 1_234_451.0}],  # unaffordable; both render 1234000
        "import_options": [{"index": 0, "cost_usd": 10.0}],
    }
    (f,) = check_actions(out, 4)
    assert f.kind == "affordability" and f.field == "repair r"


def test_storage_threshold_flip() -> None:
    out = {"storage_ml": 2999.6, "capacity_ml": 12000.0}  # 0.24997 C renders as 3000 = 0.25 C
    (f,) = check_observation(out, 4, {"replan_storage_frac": 0.25})
    assert f.kind == "storage_threshold"
    assert not check_observation({"storage_ml": 2990.0, "capacity_ml": 12000.0}, 4, {"x": 0.25})


def test_hazard_checks() -> None:
    ok = {
        "hazards": {
            "network_failure_daily_prob": 0.004,
            "demand_spike_onset_daily_prob": 0.01,
            "note": "n",
        }
    }
    assert not check_forecast(ok, 4)
    tied = {"hazards": {"a": 0.0100001, "b": 0.0100002, "note": "n"}}
    assert [f.kind for f in check_forecast(tied, 4)] == ["hazard"]


def test_max_errors_walks_nested_values() -> None:
    errors: dict[str, float] = {}
    max_errors({"rows": [{"x": 1.23456}, {"x": 9.87654}], "n": 3, "ok": True}, 4, "t", errors)
    assert set(errors) == {"t.rows[].x"}
    assert abs(errors["t.rows[].x"] - abs(9.87654 - 9.877)) < 1e-12


def test_large_storage_rounds_to_10_ml_and_can_flip_a_threshold() -> None:
    """Storage >= 10,000 ML renders to 10 ML steps at 4 significant digits (the case the
    pilot replay never reached): a threshold at 10,000 ML (0.25 x 40,000 ML) is crossed in
    the rendering when storage is just below it, and not when it is above or clearly below."""
    cap = 40_000.0
    assert rendered(10_004.9, 4) == 10_000.0 and rendered(12_345.0, 4) == 12_340.0
    just_below = {"storage_ml": 9_999.6, "capacity_ml": cap}  # renders as 10,000 (>= threshold)
    (f,) = check_observation(just_below, 4, {"reserve_frac": 0.25})
    assert f.kind == "storage_threshold" and f.field == "reserve_frac"
    assert not check_observation({"storage_ml": 10_004.9, "capacity_ml": cap}, 4, {"r": 0.25})
    assert not check_observation({"storage_ml": 9_990.0, "capacity_ml": cap}, 4, {"r": 0.25})
    # a threshold that is not a 10 ML multiple: 0.2501 x 40,000 = 10,004 ML. Storage just
    # above it (10,004.5) renders as 10,000, below it: a flip in the other direction.
    (g,) = check_observation({"storage_ml": 10_004.5, "capacity_ml": cap}, 4, {"t": 0.2501})
    assert g.kind == "storage_threshold"
    assert not check_observation({"storage_ml": 10_003.0, "capacity_ml": cap}, 4, {"t": 0.2501})
    errors: dict[str, float] = {}
    max_errors({"storage_ml": 10_004.9}, 4, "observe_world", errors)
    assert abs(errors["observe_world.storage_ml"] - 4.9) < 1e-9
