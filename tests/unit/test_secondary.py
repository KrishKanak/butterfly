"""Secondary comparisons (experiments/secondary.py): pairing, labelling and the method."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.analysis import IncompletePairingError, compare
from experiments.grid import NO_ARM, held_out_seeds
from experiments.secondary import LABEL, SPECS, markdown, secondary
from experiments.secondary import main as secondary_main
from simulation.config import ExperimentsConfig

_LLM: dict[str, Any] = {
    "decisions": 10,
    "fallbacks": 0,
    "llm_calls": 20,
    "invalid_calls": 0,
    "retried_calls": 0,
    "attempt_timeouts": 0,
    "attempts": 20,
    "input_tokens": 1,
    "cache_write_tokens": 0,
    "cache_read_tokens": 0,
    "output_tokens": 1,
    "wall_s": 1.0,
    "cost_usd": 0.0,
    "unconfirmed_usd": 0.0,
    "rollouts_used": 0,
}


def _ep(variant: str, arm: str, family: str, seed: int, raw: float, **extra: Any) -> dict[str, Any]:
    llm = variant in ("B", "D")
    return {
        "arm": arm if llm else NO_ARM,
        "variant": variant,
        "family": family,
        "mismatch": "moderate",
        "seed": seed,
        "rollout_budget": 100,
        "raw_score": raw,
        "config_hash": f"{family}-{seed}",
        "decision_config_hash": "h",
        "timed_out": False,
        "terms": {"x": raw},
        "git_commit": "abc",
        "git_dirty": False,
        **(_LLM if llm else {}),
        **extra,
    }


def _grid(exp: ExperimentsConfig, n_secondary: int = 2) -> list[dict[str, Any]]:
    """Two families, three test seeds each; the secondary model on the first n_secondary."""
    big, small = exp.grid.primary_model, exp.grid.secondary_model
    seeds = held_out_seeds(exp)[:3]
    eps: list[dict[str, Any]] = []
    for f, base in (("a", 1.0), ("b", 2.0)):
        for i, s in enumerate(seeds):
            eps += [
                _ep("C", "", f, s, base),
                _ep("A+", "", f, s, base * 1.5),
                _ep("B", big, f, s, base * 2 + i),
                _ep("D", big, f, s, base + 0.1 * i),
            ]
            if i < n_secondary:
                eps += [
                    _ep("B", small, f, s, base * 3),
                    _ep("D", small, f, s, base * 1.2, fallbacks=1),
                ]
    return eps


def test_every_comparison_uses_the_primary_method(experiments_cfg: ExperimentsConfig) -> None:
    eps = _grid(experiments_cfg)
    ref = {"a": 1.0, "b": 4.0}
    out = secondary(eps, experiments_cfg, ["a", "b"], "moderate", 100, ref=ref)
    assert out["label"] == LABEL and "not the pre-registered" in LABEL
    assert [c["id"] for c in out["comparisons"]] == [s.id for s in SPECS]
    by_id = {c["id"]: c for c in out["comparisons"]}
    q1 = by_id["primary_D-primary_B"]
    assert q1["overall"]["n"] == 6 and q1["overall"]["wins"] == 6
    # Same numbers as calling the primary analysis's compare on the same pairs and seed.
    big = experiments_cfg.grid.primary_model
    d = {(e["family"], e["seed"]): e for e in eps if e["variant"] == "D" and e["arm"] == big}
    b = {(e["family"], e["seed"]): e for e in eps if e["variant"] == "B" and e["arm"] == big}
    want = compare(d, b, ref, experiments_cfg.analysis, experiments_cfg.analysis.bootstrap_seed)
    assert q1["overall"] == want.as_dict()
    # The secondary model's comparisons use only its own seeds (2 per family).
    small = by_id["secondary_D-C"]
    assert small["overall"]["n"] == 4
    assert small["per_family"]["a"]["seeds"] == list(held_out_seeds(experiments_cfg)[:2])
    assert small["x_fallback_decisions"] == 4 and small["x_decisions"] == 40
    assert small["y_fallback_decisions"] is None and small["y_decisions"] is None  # C: no LLM
    both = by_id["secondary_D-secondary_B"]
    assert both["y_fallback_decisions"] == 0 and both["y_decisions"] == 40
    assert small["per_family"]["b"]["normalized_mean"] == {
        "x": pytest.approx(2.4 / 4.0),
        "y": pytest.approx(2.0 / 4.0),
    }
    assert "SECONDARY" in markdown(out)


def test_a_missing_second_variant_is_an_error(experiments_cfg: ExperimentsConfig) -> None:
    eps = [e for e in _grid(experiments_cfg) if not (e["variant"] == "C" and e["family"] == "b")]
    with pytest.raises(IncompletePairingError):
        secondary(eps, experiments_cfg, ["a", "b"], "moderate", 100, ref={"a": 1.0, "b": 1.0})


def test_pairs_on_different_worlds_are_refused(experiments_cfg: ExperimentsConfig) -> None:
    eps = _grid(experiments_cfg)
    for e in eps:
        if e["variant"] == "C" and e["family"] == "a":
            e["config_hash"] = "other"
            break
    with pytest.raises(ValueError, match="different world"):
        secondary(eps, experiments_cfg, ["a", "b"], "moderate", 100, ref={"a": 1.0, "b": 1.0})


def test_secondary_refuses_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "archived_transport_fallbacks.jsonl"
    p.write_text(json.dumps({"variant": "D"}) + "\n")
    assert secondary_main([str(p), "--name", "x"]) == 2
    assert not (tmp_path / "results").exists()
