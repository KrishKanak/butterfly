"""EXPLORATORY (not pre-registered): summaries behind the post-hoc grid-v04 findings.

1. Weighted objective contributions per term, per variant (drought, demand_surge).
2. Drought: per-seed D - C spend / imports / score against the episode's mismatch draw.
3. Demand surge: restriction, storage and import timing relative to the true surge window.
4. Distribution of per-pair normalized D - C differences, per family.

Input: replay rows from ``exploratory.replay``, the run's ``episodes.jsonl`` and the primary
analysis JSON (for Variant A's reference). Prints text only; hypotheses, never results.

    python -m exploratory.findings --rows results/exploratory/grid-v04-replay.json \\
        --episodes results/experiments/grid-v04/episodes.jsonl \\
        --analysis results/analysis/primary-v04.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from counterfactual.evaluate import Objective
from simulation.config import load_experiments, load_world

Row = dict[str, Any]
# Normalized D - C bins for the histogram (negative = D better).
EDGES = (-1.0, -0.2, -0.1, -0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.1, 0.2, 1.0)
TOP_N = 5  # pairs counted as the "largest" in the distribution summary


def contributions(obj: Objective, t: dict[str, float]) -> dict[str, float]:
    """Each term's weighted share of the raw score (they sum to ``obj.score``)."""
    w, s = obj.weights, obj.scale
    discretionary = (
        t["unmet_discretionary_ml"] + obj.curtailment_weight * t["curtailed_discretionary_ml"]
    )
    return {
        "essential": w.unmet_essential * t["unmet_essential_ml"] / s.unmet_essential_ml,
        "discretionary": w.unmet_discretionary * discretionary / s.unmet_discretionary_ml,
        "spend": w.spend * t["spend_usd"] / s.spend_usd,
        "severe_days": w.severe_shortage_days * t["severe_shortage_days"] / s.severe_shortage_days,
        "satisfaction": w.satisfaction_loss * t["satisfaction_loss"] / s.satisfaction_loss,
        "terminal_reserve": w.terminal_reserve
        * t["terminal_reserve_deficit_ml"]
        / s.terminal_reserve_deficit_ml,
    }


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    rx = np.argsort(np.argsort(np.asarray(x)))
    ry = np.argsort(np.argsort(np.asarray(y)))
    return float(np.corrcoef(rx, ry)[0, 1])


def _index(rows: Sequence[Row]) -> dict[tuple[str, str, int], Row]:
    return {(r["variant"], r["family"], int(r["seed"])): r for r in rows}


def _seeds(rows: Sequence[Row], family: str) -> list[int]:
    return sorted({int(r["seed"]) for r in rows if r["family"] == family})


def contribution_table(obj: Objective, rows: Sequence[Row], family: str) -> list[str]:
    idx, seeds = _index(rows), _seeds(rows, family)
    variants = [v for v in ("D", "C", "A+") if (v, family, seeds[0]) in idx]
    means: dict[str, dict[str, float]] = {}
    for v in variants:
        cs = [contributions(obj, idx[(v, family, x)]["terms"]) for x in seeds]
        means[v] = {k: st.fmean(c[k] for c in cs) for k in cs[0]}
    out = [f"== {family}: mean weighted contribution to the raw score (lower is better)"]
    for k in means[variants[0]]:
        out.append("  " + f"{k:17s} " + "  ".join(f"{v} {means[v][k]:.4f}" for v in variants))
    out.append(
        "  " + f"{'TOTAL':17s} " + "  ".join(f"{v} {sum(means[v].values()):.4f}" for v in variants)
    )
    return out


def mismatch_links(rows: Sequence[Row], family: str = "drought") -> list[str]:
    """Spearman correlation of per-seed D - C differences with the mismatch draw."""
    idx, seeds = _index(rows), _seeds(rows, family)
    d = {x: idx[("D", family, x)] for x in seeds}
    c = {x: idx[("C", family, x)] for x in seeds}
    pm = d[seeds[0]]["repair_ids"].index("pressure_mgmt")
    spend = [d[x]["spend_total"] - c[x]["spend_total"] for x in seeds]
    score = [d[x]["raw_score"] - c[x]["raw_score"] for x in seeds]
    draws: dict[str, list[float]] = {
        "forecast_bias": [d[x]["mismatch"]["forecast_bias"] for x in seeds],
        "leakage_error": [d[x]["mismatch"]["leakage_error"] for x in seeds],
        "elasticity_error": [d[x]["mismatch"]["elasticity_error"] for x in seeds],
        "pressure_mgmt_delay": [float(d[x]["mismatch"]["repair_delay_days"][pm]) for x in seeds],
    }
    out = [f"== {family}: Spearman rho of per-seed D - C with the mismatch draw (n={len(seeds)})"]
    for name, vals in draws.items():
        out.append(
            f"  {name:20s} vs D-C spend {spearman(vals, spend):+.2f} | "
            f"vs D-C raw score {spearman(vals, score):+.2f}"
        )
    for name in ("forecast_bias", "leakage_error", "elasticity_error"):
        for label, sign in (("<0", -1.0), (">0", 1.0)):
            sel = [x for x in seeds if d[x]["mismatch"][name] * sign > 0]
            if sel:
                gap = st.fmean(d[x]["spend_total"] - c[x]["spend_total"] for x in sel)
                out.append(f"  {name} {label}: n={len(sel):2d} mean D-C spend ${gap / 1e6:+.3f}M")
    return out


def surge_behaviour(rows: Sequence[Row], family: str = "demand_surge") -> list[str]:
    """Restriction, storage and import orders before / during / after the true surge."""
    idx, seeds = _index(rows), _seeds(rows, family)
    out = [f"== {family}: behaviour around the true surge window (hidden world data)"]
    for v in ("A+", "C", "D"):
        pre: list[float] = []
        during: list[float] = []
        at_start: list[float] = []
        orders = [0, 0, 0]
        for x in seeds:
            r = idx[(v, family, x)]
            a = int(r["surge"]["start_day"])
            b = min(a + int(r["surge"]["duration_days"]), len(r["daily_restriction"]))
            pre.append(st.fmean(r["daily_restriction"][:a]))
            during.append(st.fmean(r["daily_restriction"][a:b]))
            at_start.append(r["daily_storage_ml"][a - 1])
            for i in r["imports"]:
                orders[0 if i["day"] < a else 1 if i["day"] < b else 2] += 1
        out.append(
            f"  {v:2s} restriction before {st.fmean(pre):.2f} during {st.fmean(during):.2f} | "
            f"storage at surge start {st.fmean(at_start):.0f} ML | import orders "
            f"before/during/after {orders[0]}/{orders[1]}/{orders[2]}"
        )
    best = sum(
        idx[("A+", family, x)]["raw_score"]
        < min(idx[("C", family, x)]["raw_score"], idx[("D", family, x)]["raw_score"])
        for x in seeds
    )
    out.append(f"  A+ best of A+/C/D on {best}/{len(seeds)} seeds")
    return out


def pair_distribution(
    episodes: Sequence[Row], ref: dict[str, float], mismatch: str = "moderate"
) -> list[str]:
    """Per-family distribution of normalized D - C (A-normalized, as in the analysis)."""
    d = {
        (e["family"], e["seed"]): e
        for e in episodes
        if e["variant"] == "D" and e["mismatch"] == mismatch
    }
    c = {
        (e["family"], e["seed"]): e
        for e in episodes
        if e["variant"] == "C" and e["mismatch"] == mismatch
    }
    out = ["== normalized D - C per pair (negative = D better)"]
    pooled: list[float] = []
    for fam, a_ref in ref.items():
        diffs = np.array(
            [(d[k]["raw_score"] - c[k]["raw_score"]) / a_ref for k in d if k[0] == fam]
        )
        if diffs.size == 0:
            continue
        pooled += diffs.tolist()
        wins, losses = diffs[diffs < 0], diffs[diffs > 0]
        top = np.sort(np.abs(diffs))[::-1][:TOP_N].sum() / np.abs(diffs).sum()
        q = np.quantile(diffs, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        out.append(
            f"  {fam:13s} mean {diffs.mean():+.4f} median {np.median(diffs):+.4f} | "
            f"wins {wins.size} (mean {wins.mean() if wins.size else 0.0:+.4f}) "
            f"losses {losses.size} (mean {losses.mean() if losses.size else 0.0:+.4f}) | "
            f"top-{TOP_N} share {top:.0%}"
        )
        out.append("    quantiles 0/10/25/50/75/90/100%: " + " ".join(f"{v:+.3f}" for v in q))
        out.append(f"    histogram {list(EDGES)}: {np.histogram(diffs, bins=EDGES)[0].tolist()}")
    a = np.sort(np.array(pooled))
    out.append(
        f"  ALL mean {a.mean():+.4f} median {np.median(a):+.4f} | without the {TOP_N} largest "
        f"D wins {a[TOP_N:].mean():+.4f}, without the {TOP_N} largest D losses "
        f"{a[:-TOP_N].mean():+.4f}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="output of exploratory.replay")
    ap.add_argument("--episodes", type=Path, required=True, help="the run's episodes.jsonl")
    ap.add_argument("--analysis", type=Path, required=True, help="primary analysis JSON")
    args = ap.parse_args(argv)
    rows: list[Row] = json.loads(args.rows.read_text())
    episodes = [json.loads(x) for x in args.episodes.read_text().splitlines() if x.strip()]
    analysis: dict[str, Any] = json.loads(args.analysis.read_text())
    ref: dict[str, float] = analysis["a_reference"]["mean_raw_by_family"]
    obj = Objective.from_config(load_world(), load_experiments().objective)
    out = ["EXPLORATORY (not pre-registered): hypotheses, not results", ""]
    for fam in sorted({r["family"] for r in rows}):
        out += [*contribution_table(obj, rows, fam), ""]
    if any(r["family"] == "drought" for r in rows):
        out += [*mismatch_links(rows), ""]
    if any(r["family"] == "demand_surge" for r in rows):
        out += [*surge_behaviour(rows), ""]
    out += pair_distribution(episodes, ref, analysis["mismatch"])
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
