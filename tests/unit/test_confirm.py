"""Confirmatory analysis (SPEC §9.1b): Holm step-down, one-sided bootstrap direction, the sign
test, completeness and the backend-error guard, on synthetic result lines (no simulation)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from experiments.analysis import IncompletePairingError
from experiments.confirm import (
    HYPOTHESES,
    BackendErrorFallbackError,
    confirm,
    holm,
    markdown,
    one_sided_bootstrap,
    sign_test_p,
)
from experiments.grid import NO_ARM, confirmation_seeds
from simulation.config import ExperimentsConfig

ARM = "claude-sonnet-5-5"
FAMILIES = ("drought", "demand_surge", "pipe_failure", "combined")
LEVELS = ("none", "severe")


def _line(variant: str, family: str, level: str, seed: int, score: float) -> dict[str, Any]:
    llm = variant == "D"
    return {
        "arm": ARM if llm else NO_ARM,
        "variant": variant,
        "family": family,
        "mismatch": level,
        "seed": seed,
        "rollout_budget": 100,
        "raw_score": score,
        "config_hash": f"{family}-{level}-{seed}",
        "decision_config_hash": "h",
        "terms": {"spend_usd": 1e6 * score},
        "timed_out": False,
        "fallbacks": 0,
        "decision_records": [{"fallback_reason": None}] if llm else None,
        "git_commit": "c0ffee",
        "git_dirty": False,
    }


def _episodes(exp: ExperimentsConfig) -> list[dict[str, Any]]:
    """D worse than C in drought, A+ best in demand surge, every seed."""
    out: list[dict[str, Any]] = []
    for lv in LEVELS:
        for f in FAMILIES:
            for i, s in enumerate(confirmation_seeds(exp)):
                base = 1.0 + 0.01 * i
                d = base + (0.1 if f == "drought" else 0.0)
                aplus = base - (0.2 if f == "demand_surge" else -0.05)
                out += [
                    _line("D", f, lv, s, d),
                    _line("C", f, lv, s, base + 0.001),
                    _line("A+", f, lv, s, aplus),
                ]
    return out


REFS: dict[str, dict[str, float]] = {lv: dict.fromkeys(FAMILIES, 1.0) for lv in LEVELS}


def test_holm_step_down() -> None:
    rejected, adjusted = holm([0.01, 0.04, 0.03, 0.005], 0.05)
    # sorted: 0.005 (<= .0125), 0.01 (<= .0167), 0.03 (> .025): stop
    assert rejected == [True, False, False, True]
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.2, 0.001], 0.05)[0] == [False, True]


def test_one_sided_p_follows_the_predicted_direction(experiments_cfg: ExperimentsConfig) -> None:
    cfg = experiments_cfg.confirmation
    pos = np.full(30, 0.1) + np.linspace(0, 0.01, 30)
    p_gt, lo, hi = one_sided_bootstrap(pos, "gt", cfg, [1, 1])
    p_lt, _, _ = one_sided_bootstrap(pos, "lt", cfg, [1, 1])
    assert p_gt == 1.0 / cfg.bootstrap_resamples and p_lt == 1.0
    assert 0.1 <= lo <= hi <= 0.11
    # Ties at zero count against the hypothesis.
    assert one_sided_bootstrap(np.zeros(5), "gt", cfg, [1, 1])[0] == 1.0


def test_sign_test() -> None:
    assert sign_test_p(3, 3) == pytest.approx(1 / 8)
    assert sign_test_p(0, 4) == 1.0 and sign_test_p(0, 0) == 1.0


def test_hypotheses_are_the_registered_six() -> None:
    assert [(h.level, h.family, h.x, h.y, h.direction) for h in HYPOTHESES] == [
        ("none", "drought", "D", "C", "gt"),
        ("severe", "drought", "D", "C", "gt"),
        ("none", "demand_surge", "A+", "C", "lt"),
        ("none", "demand_surge", "A+", "D", "lt"),
        ("severe", "demand_surge", "A+", "C", "lt"),
        ("severe", "demand_surge", "A+", "D", "lt"),
    ]


def test_confirm_supports_clear_effects_and_reports_mechanisms(
    experiments_cfg: ExperimentsConfig,
) -> None:
    exp = experiments_cfg
    res = confirm(_episodes(exp), exp, FAMILIES, ARM, 100, confirmation_seeds(exp), REFS)
    assert [t["supported"] for t in res["hypotheses"]] == [True] * 6
    h1 = res["hypotheses"][0]
    assert h1["mean_diff"] == pytest.approx(0.099) and h1["x_wins"] == 0 and h1["pairs"] == 30
    m = res["mechanisms"]
    assert m["M1"]["none"]["d_spends_more"] is True
    assert m["M2"] == {"status": "not computed (needs --rows)"}
    # C beats D by 0.001 outside drought (90 pairs) and loses in drought (30).
    assert m["M3"]["none"]["c_wins"] == 30 and m["M3"]["none"]["d_wins"] == 90
    assert "H1: none drought D - C > 0" in markdown(res)


def test_confirm_with_replay_rows(experiments_cfg: ExperimentsConfig) -> None:
    exp = experiments_cfg
    seeds = confirmation_seeds(exp)
    level_by = {"A+": 3.0, "C": 2.0, "D": 1.0}
    rows = [
        {
            "variant": v,
            "mismatch_level": lv,
            "family": f,
            "seed": s,
            "repairs": [{"day": 5, "id": "pressure_mgmt"}] if v == "D" else [],
            "daily_restriction": [level_by[v]] * 90,
            "surge": {"start_day": 0 if s == seeds[0] else 30, "duration_days": 20},
        }
        for v in ("A+", "C", "D")
        for lv in LEVELS
        for f in ("drought", "demand_surge")
        for s in seeds
    ]
    res = confirm(_episodes(exp), exp, FAMILIES, ARM, 100, seeds, REFS, rows)
    m = res["mechanisms"]
    assert m["M1"]["severe"]["pressure_mgmt_episodes"] == {"D": 30, "C": 0}
    assert m["M2"]["none"]["order_aplus_gt_c_gt_d"] is True
    assert m["M2"]["none"]["seeds_with_surge_on_day_0_skipped"] == 1


def test_confirm_refuses_incomplete_runs_and_backend_error_fallbacks(
    experiments_cfg: ExperimentsConfig,
) -> None:
    exp = experiments_cfg
    seeds = confirmation_seeds(exp)
    eps = _episodes(exp)
    missing_c = [
        e
        for e in eps
        if not (e["variant"] == "C" and e["seed"] == seeds[0] and e["mismatch"] == "none")
    ]
    with pytest.raises(IncompletePairingError):
        confirm(missing_c, exp, FAMILIES, ARM, 100, seeds, REFS)
    eps[0]["decision_records"] = [{"fallback_reason": "backend error: API error x (HTTP 529)"}]
    with pytest.raises(BackendErrorFallbackError):
        confirm(eps, exp, FAMILIES, ARM, 100, seeds, REFS)
