"""SYNTHETIC analysis files for CI (no results, no API, no engine runs).

CI has no ``results/`` (git-ignored), yet the site's numbers-match check must run there. This
writes analysis files with the same structure as the real ones, from made-up episode scores
passed through the real analysis code (``experiments.analysis``, ``experiments.secondary``),
plus a hand-written confirmatory file and ledgers. ``replay.bundle --fixture`` marks the bundle,
and the site then shows a "fixture data, not results" banner on every page.

    python -m replay.fixture --out build/fixture
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from experiments.analysis import analyse
from experiments.grid import NO_ARM, confirmation_seeds, held_out_seeds
from experiments.secondary import secondary
from simulation.config import ExperimentsConfig, load_experiments, load_scenarios

_LLM: dict[str, Any] = {
    "decisions": 10,
    "fallbacks": 0,
    "llm_calls": 20,
    "invalid_calls": 0,
    "retried_calls": 0,
    "attempt_timeouts": 0,
    "attempts": 20,
    "input_tokens": 1000,
    "cache_write_tokens": 0,
    "cache_read_tokens": 0,
    "output_tokens": 100,
    "wall_s": 30.0,
    "cost_usd": 0.1,
    "unconfirmed_usd": 0.0,
    "rollouts_used": 400,
}


def _ep(
    variant: str, arm: str, family: str, mismatch: str, seed: int, raw: float, **extra: Any
) -> dict[str, Any]:
    llm = variant in ("B", "D")
    return {
        "arm": arm if llm else NO_ARM,
        "variant": variant,
        "family": family,
        "mismatch": mismatch,
        "seed": seed,
        "rollout_budget": 100,
        "raw_score": raw,
        "config_hash": f"{family}-{mismatch}-{seed}",
        "decision_config_hash": "fixture",
        "timed_out": False,
        "terms": {"spend": raw / 2, "unmet": raw / 2},
        "git_commit": "fixture",
        "git_dirty": False,
        **(_LLM if llm else {}),
        **extra,
    }


def episodes(exp: ExperimentsConfig, families: list[str]) -> list[dict[str, Any]]:
    """Made-up scores: deterministic, varied, with ties absent."""
    big, small = exp.grid.primary_model, exp.grid.secondary_model
    out: list[dict[str, Any]] = []
    for fi, f in enumerate(families):
        base = 0.1 + 0.02 * fi
        for i, s in enumerate(held_out_seeds(exp)[:4]):
            w = 0.001 * ((i * 7 + fi * 3) % 5 - 2)
            out += [
                _ep("C", "", f, "moderate", s, base),
                _ep("A+", "", f, "moderate", s, base * 1.1),
                _ep("B", big, f, "moderate", s, base * 1.3 + w),
                _ep("D", big, f, "moderate", s, base + w),
            ]
            if i < 3:
                out += [
                    _ep("B", small, f, "moderate", s, base * 1.5 + w),
                    _ep("D", small, f, "moderate", s, base * 1.05 + w, fallbacks=1),
                ]
        for lv in ("none", "severe"):
            for i, s in enumerate(confirmation_seeds(exp)[:4]):
                w = 0.002 * ((i * 5 + fi) % 4 - 1.5)
                out += [
                    _ep("C", "", f, lv, s, base),
                    _ep("A+", "", f, lv, s, base * 1.05),
                    _ep("D", big, f, lv, s, base + w),
                ]
    return out


def confirm_doc(families: list[str]) -> dict[str, Any]:
    hyps: list[dict[str, Any]] = []
    for n, (lv, fam, x, y) in enumerate(
        [("none", families[0], "D", "C"), ("severe", families[0], "D", "C")]
        + [(lv, families[1], "A+", v) for lv in ("none", "severe") for v in ("C", "D")],
        start=1,
    ):
        hyps.append(
            {
                "hypothesis": f"H{n}: {lv} {fam} {x} - {y} {'>' if x == 'D' else '<'} 0",
                "number": n,
                "level": lv,
                "family": fam,
                "x": x,
                "y": y,
                "direction": "gt" if x == "D" else "lt",
                "pairs": 4,
                "mean_diff": 0.01 * n * (1 if x == "D" else -1),
                "ci_low": 0.01 * n - 0.02,
                "ci_high": 0.01 * n + 0.02,
                "p_one_sided": 0.01 * n,
                "holm_adjusted_p": min(1.0, 0.06 * n),
                "supported": n % 2 == 1,
                "x_wins": 1,
                "ties": 0,
                "x_losses": 3,
            }
        )
    levels = ("none", "severe")
    return {
        "analysis": "FIXTURE",
        "seed_set": "confirmation",
        "arm": "fixture",
        "config": {"alpha": 0.05},
        "hypotheses": hyps,
        "mechanisms": {
            "M1": {
                lv: {
                    "pairs": 4,
                    "mean_spend_diff_usd": 1.5e5,
                    "ci_low_usd": -2.5e4,
                    "ci_high_usd": 3.25e5,
                    "d_spends_more": True,
                }
                for lv in levels
            },
            "M2": {
                lv: {
                    "mean_restriction_before_surge": {"A+": 3.0, "C": 2.25, "D": 1.5},
                    "order_aplus_gt_c_gt_d": True,
                }
                for lv in levels
            },
            "M3": {
                lv: {"pairs": 16, "c_wins": 9, "d_wins": 6, "ties": 1, "p_one_sided": 0.3}
                for lv in levels
            },
        },
        "d_fallbacks": {lv: 0 for lv in levels},
        "input_code_versions": [{"git_commit": "fixture", "lines": 48, "dirty_lines": 0}],
    }


def write(out: Path) -> dict[str, Path]:
    exp = load_experiments()
    families = list(load_scenarios().families)
    eps = episodes(exp, families)
    ref = {f: 0.12 + 0.02 * i for i, f in enumerate(families)}
    big = exp.grid.primary_model
    test, conf = list(held_out_seeds(exp)[:4]), list(confirmation_seeds(exp)[:4])
    docs: dict[str, Any] = {
        "primary": analyse(eps, exp, families, big, "moderate", 100, test, ref=ref),
        "confirm": confirm_doc(families),
        "secondary": secondary(eps, exp, families, "moderate", 100, ref=ref),
        "levels-none": analyse(eps, exp, families, big, "none", 100, conf, ref=ref),
        "levels-severe": analyse(eps, exp, families, big, "severe", 100, conf, ref=ref),
        "ledger-a": {"run_id": "fixture-a", "spent_usd": 12.5, "unconfirmed_usd": 2.25},
        "ledger-b": {"run_id": "fixture-b", "spent_usd": 3.75, "unconfirmed_usd": 0.0},
    }
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, doc in docs.items():
        paths[name] = out / f"{name}.json"
        paths[name].write_text(json.dumps(doc, indent=1))
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    paths = write(args.out)
    print(f"wrote {len(paths)} SYNTHETIC fixture files to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
