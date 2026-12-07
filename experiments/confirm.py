"""Pre-registered confirmatory analysis of the mismatch none/severe run (SPEC v0.4.2 §9.1b).

Six directional hypotheses on fresh confirmation seeds, scores normalized by Variant A's
development-seed mean for the same family and mismatch level (as §9.1):

    H1  none    drought       D - C  > 0   (D worse than C)
    H2  severe  drought       D - C  > 0
    H3  none    demand_surge  A+ - C < 0   (A+ better than C)
    H4  none    demand_surge  A+ - D < 0
    H5  severe  demand_surge  A+ - C < 0
    H6  severe  demand_surge  A+ - D < 0

Each: the paired mean difference over the family's seeds, a percentile bootstrap (pairs
resampled with replacement; numpy generator seeded ``[bootstrap_seed, h]``), a one-sided
p-value = the share of resampled means on the wrong side of 0 or at 0 (floored at
1 / resamples), Holm-Bonferroni over H1-H6 at the configured family-wise alpha, and raw
win/tie/loss counts. Mechanism checks (reported, outside the Holm family):

    M1  drought: D - C spend (paired mean, bootstrap CI); episodes that start pressure_mgmt
    M2  demand_surge: mean restriction before the true surge onset, A+ > C > D?
    M3  all families: C beats D in more than half of the non-tied pairs (one-sided sign test)

M1's repair counts and M2 need what each policy did, which A+ and C result lines do not
record: they come from ``--rows``, the output of ``exploratory.replay`` on this run (an exact,
cache-only replay). Without ``--rows`` they are reported as not computed.

    python -m experiments.confirm results/experiments/<run>/episodes.jsonl --name <name> \\
        [--rows results/analysis/<name>-rows.json]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from experiments.analysis import (
    Pair,
    a_reference,
    code_versions,
    load,
    paired,
    select,
)
from experiments.grid import EPISODES_FILE, NO_ARM, confirmation_seeds
from simulation.config import (
    ConfirmationConfig,
    ExperimentsConfig,
    load_agent,
    load_experiments,
    load_scenarios,
)

Direction = Literal["gt", "lt"]  # the hypothesis predicts x - y > 0 ("gt") or < 0 ("lt")
Episodes = dict[Pair, dict[str, Any]]

# Fallback reasons that §9.1 says must have been re-run, never analysed: transport failures
# and HTTP 5xx / 408 / 409 / 429 responses (fallback reasons only, never scores).
BACKEND_ERROR = re.compile(
    r"backend error: (connection error|timeout|API error \w+ \(HTTP (5\d\d|408|409|429)\))"
)
PRESSURE_MGMT = "pressure_mgmt"


class BackendErrorFallbackError(ValueError):
    """A D episode with a backend-error fallback is in the input (§9.1: re-run it first)."""


@dataclass(frozen=True)
class Hypothesis:
    number: int
    level: str
    family: str
    x: str  # variant on the left of the difference
    y: str
    direction: Direction

    def label(self) -> str:
        sign = ">" if self.direction == "gt" else "<"
        return f"H{self.number}: {self.level} {self.family} {self.x} - {self.y} {sign} 0"


HYPOTHESES: tuple[Hypothesis, ...] = (
    Hypothesis(1, "none", "drought", "D", "C", "gt"),
    Hypothesis(2, "severe", "drought", "D", "C", "gt"),
    Hypothesis(3, "none", "demand_surge", "A+", "C", "lt"),
    Hypothesis(4, "none", "demand_surge", "A+", "D", "lt"),
    Hypothesis(5, "severe", "demand_surge", "A+", "C", "lt"),
    Hypothesis(6, "severe", "demand_surge", "A+", "D", "lt"),
)


# --------------------------------------------------------------------------- statistics


def one_sided_bootstrap(
    diffs: np.ndarray, direction: Direction, cfg: ConfirmationConfig, seed: Sequence[int]
) -> tuple[float, float, float]:
    """One-sided p-value and two-sided percentile interval of the mean of ``diffs``.

    p = the share of resampled means on the wrong side of 0, ties at 0 counted against the
    hypothesis; floored at 1 / resamples (a bootstrap cannot show a smaller p)."""
    rng = np.random.default_rng(list(seed))
    idx = rng.integers(0, len(diffs), size=(cfg.bootstrap_resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    wrong = means <= 0 if direction == "gt" else means >= 0
    p = max(float(wrong.mean()), 1.0 / cfg.bootstrap_resamples)
    alpha = (1.0 - cfg.ci_level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return p, float(lo), float(hi)


def holm(p_values: Sequence[float], alpha: float) -> tuple[list[bool], list[float]]:
    """Holm-Bonferroni step-down: which hypotheses are rejected (supported), and the
    Holm-adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    rejected = [False] * m
    adjusted = [1.0] * m
    running = 0.0
    still_rejecting = True
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
        if still_rejecting and p_values[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            still_rejecting = False
    return rejected, adjusted


def sign_test_p(successes: int, n: int) -> float:
    """One-sided exact sign test: P(X >= successes) for X ~ Binomial(n, 1/2)."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(successes, n + 1)) / 2.0**n


def _wtl(x: Episodes, y: Episodes) -> tuple[int, int, int]:
    """Wins / ties / losses of ``x`` against ``y`` on raw scores (lower is better)."""
    w = t = loss = 0
    for p in x:
        a, b = x[p]["raw_score"], y[p]["raw_score"]
        w += a < b
        t += a == b
        loss += a > b
    return w, t, loss


# --------------------------------------------------------------------------- selection


def _backend_error_fallback(episode: dict[str, Any]) -> bool:
    records: list[dict[str, Any]] = episode.get("decision_records") or []
    return any(BACKEND_ERROR.search(str(r.get("fallback_reason") or "")) for r in records)


def _check_no_backend_error_fallbacks(episodes: list[dict[str, Any]]) -> None:
    bad = sorted(
        (e["variant"], e["family"], e["mismatch"], int(e["seed"]))
        for e in episodes
        if _backend_error_fallback(e)
    )
    if bad:
        raise BackendErrorFallbackError(
            f"episodes with backend-error fallbacks must be re-run first (SPEC §9.1): {bad}"
        )


def _variants(
    episodes: list[dict[str, Any]], level: str, arm: str, budget: int, seeds: set[int]
) -> dict[str, Episodes]:
    """D, C and A+ at one mismatch level, complete and paired on the same worlds."""
    d = select(episodes, "D", arm, level, budget, seeds)
    c = select(episodes, "C", NO_ARM, level, budget, seeds)
    ap = select(episodes, "A+", NO_ARM, level, None, seeds)
    d, c, _ = paired(d, c, allow_incomplete=False)
    d, ap, _ = paired(d, ap, allow_incomplete=False)
    expected = len(seeds) * len({p[0] for p in d})
    if len(d) != expected or not d:
        raise ValueError(f"{level}: expected {expected} D/C/A+ triples, got {len(d)}")
    return {"D": d, "C": c, "A+": ap}


def _family(eps: Episodes, family: str) -> Episodes:
    return {p: e for p, e in eps.items() if p[0] == family}


# --------------------------------------------------------------------------- analysis


def confirm(
    episodes: list[dict[str, Any]],
    exp: ExperimentsConfig,
    families: Sequence[str],
    arm: str,
    budget: int,
    seeds: Sequence[int],
    refs: dict[str, dict[str, float]] | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The §9.1b analysis. ``refs`` (A's dev-seed means by level and family) is computed when
    not given; ``rows`` (exploratory.replay output) enables M1's repair counts and M2."""
    cfg = exp.confirmation
    seed_set = set(seeds)
    _check_no_backend_error_fallbacks(episodes)
    refs = refs or {lv: a_reference(families, lv, exp) for lv in cfg.mismatch_levels}
    by_level = {lv: _variants(episodes, lv, arm, budget, seed_set) for lv in cfg.mismatch_levels}

    tests: list[dict[str, Any]] = []
    for h in HYPOTHESES:
        x = _family(by_level[h.level][h.x], h.family)
        y = _family(by_level[h.level][h.y], h.family)
        ref = refs[h.level][h.family]
        diffs = np.asarray([(x[p]["raw_score"] - y[p]["raw_score"]) / ref for p in sorted(x)])
        p, lo, hi = one_sided_bootstrap(diffs, h.direction, cfg, [cfg.bootstrap_seed, h.number])
        w, t, loss = _wtl(x, y)
        tests.append(
            {
                "hypothesis": h.label(),
                "number": h.number,
                "level": h.level,
                "family": h.family,
                "x": h.x,
                "y": h.y,
                "direction": h.direction,
                "pairs": len(diffs),
                "mean_diff": float(diffs.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "p_one_sided": p,
                "x_wins": w,
                "ties": t,
                "x_losses": loss,
                "a_reference_raw": ref,
            }
        )
    rejected, adjusted = holm([t["p_one_sided"] for t in tests], cfg.alpha)
    for t, r, a in zip(tests, rejected, adjusted, strict=True):
        t["holm_adjusted_p"] = a
        t["supported"] = r

    return {
        "analysis": "confirmatory, mismatch none/severe (SPEC v0.4.2 §9.1b)",
        "seed_set": "confirmation",
        "seeds": sorted(seed_set),
        "arm": arm,
        "rollout_budget": budget,
        "config": cfg.model_dump(),
        "d_decision_config_hash": sorted(
            {e["decision_config_hash"] for lv in by_level.values() for e in lv["D"].values()}
        ),
        "input_code_versions": code_versions(episodes),
        "a_reference": {"seeds": list(exp.seeds.dev), "mean_raw_by_level_family": refs},
        "hypotheses": tests,
        "mechanisms": {
            "M1": _m1(by_level, cfg, rows),
            "M2": _m2(by_level, rows),
            "M3": _m3(by_level),
        },
        "timed_out_d": {
            lv: sorted([list(p) for p, e in v["D"].items() if e["timed_out"]])
            for lv, v in by_level.items()
        },
        "d_fallbacks": {
            lv: sum(e["fallbacks"] for e in v["D"].values()) for lv, v in by_level.items()
        },
    }


def _rows_index(rows: list[dict[str, Any]] | None) -> dict[tuple[str, str, str, int], Any] | None:
    if rows is None:
        return None
    return {(r["variant"], r["mismatch_level"], r["family"], int(r["seed"])): r for r in rows}


def _m1(
    by_level: dict[str, dict[str, Episodes]],
    cfg: ConfirmationConfig,
    rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Drought: does D spend more than C, and start pressure_mgmt in more episodes?"""
    idx = _rows_index(rows)
    out: dict[str, Any] = {}
    for i, (lv, v) in enumerate(by_level.items()):
        d, c = _family(v["D"], "drought"), _family(v["C"], "drought")
        diffs = np.asarray(
            [d[p]["terms"]["spend_usd"] - c[p]["terms"]["spend_usd"] for p in sorted(d)]
        )
        _, lo, hi = one_sided_bootstrap(diffs, "gt", cfg, [cfg.bootstrap_seed, 100 + i])
        row: dict[str, Any] = {
            "pairs": len(diffs),
            "mean_spend_diff_usd": float(diffs.mean()),
            "ci_low_usd": lo,
            "ci_high_usd": hi,
            "d_spends_more": lo > 0,
        }
        if idx is None:
            row["pressure_mgmt_episodes"] = "not computed (needs --rows)"
        else:
            row["pressure_mgmt_episodes"] = {
                var: sum(
                    any(
                        r["id"] == PRESSURE_MGMT for r in idx[(var, lv, "drought", p[1])]["repairs"]
                    )
                    for p in d
                )
                for var in ("D", "C")
            }
        out[lv] = row
    return out


def _m2(
    by_level: dict[str, dict[str, Episodes]], rows: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Demand surge: mean restriction level before the true surge onset (hidden world data,
    offline only), and whether A+ > C > D."""
    idx = _rows_index(rows)
    if idx is None:
        return {"status": "not computed (needs --rows)"}
    out: dict[str, Any] = {}
    for lv, v in by_level.items():
        pairs = sorted(_family(v["D"], "demand_surge"))
        means: dict[str, float] = {}
        skipped = 0
        for var in ("A+", "C", "D"):
            vals: list[float] = []
            for p in pairs:
                r = idx[(var, lv, "demand_surge", p[1])]
                start = int(r["surge"]["start_day"])
                if start == 0:
                    skipped += var == "A+"
                    continue
                vals.append(statistics.fmean(r["daily_restriction"][:start]))
            means[var] = statistics.fmean(vals)
        out[lv] = {
            "mean_restriction_before_surge": means,
            "seeds_with_surge_on_day_0_skipped": skipped,
            "order_aplus_gt_c_gt_d": means["A+"] > means["C"] > means["D"],
        }
    return out


def _m3(by_level: dict[str, dict[str, Episodes]]) -> dict[str, Any]:
    """All families pooled: does C beat D in more than half of the non-tied pairs?"""
    out: dict[str, Any] = {}
    for lv, v in by_level.items():
        d_wins, ties, c_wins = _wtl(v["D"], v["C"])
        n = d_wins + c_wins
        out[lv] = {
            "pairs": len(v["D"]),
            "c_wins": c_wins,
            "d_wins": d_wins,
            "ties": ties,
            "p_one_sided": sign_test_p(c_wins, n),
        }
    return out


# --------------------------------------------------------------------------- report


def markdown(result: dict[str, Any]) -> str:
    lines = [
        f"## Confirmatory analysis ({result['arm']}, budget {result['rollout_budget']}, "
        f"confirmation seeds {result['seeds'][0]}-{result['seeds'][-1]})",
        "",
        "Normalized by Variant A's dev-seed mean per family and level (A = 1.0). "
        f"Holm-Bonferroni over H1-H6 at alpha {result['config']['alpha']}.",
        "",
        "| hypothesis | pairs | mean diff | 95% CI | one-sided p | Holm p | x W / T / L "
        "| supported |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in result["hypotheses"]:
        lines.append(
            f"| {t['hypothesis']} | {t['pairs']} | {t['mean_diff']:+.4f} | "
            f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['p_one_sided']:.4f} | "
            f"{t['holm_adjusted_p']:.4f} | {t['x_wins']} / {t['ties']} / {t['x_losses']} | "
            f"{'yes' if t['supported'] else 'not supported'} |"
        )
    m = result["mechanisms"]
    lines += ["", "Mechanism checks (reported, not in the Holm family):", ""]
    for lv, r in m["M1"].items():
        lines.append(
            f"- M1 {lv}: D - C drought spend ${r['mean_spend_diff_usd'] / 1e6:+.3f}M "
            f"[{r['ci_low_usd'] / 1e6:+.3f}, {r['ci_high_usd'] / 1e6:+.3f}]; "
            f"pressure_mgmt episodes {r['pressure_mgmt_episodes']}"
        )
    if "status" in m["M2"]:
        lines.append(f"- M2: {m['M2']['status']}")
    else:
        for lv, r in m["M2"].items():
            means = ", ".join(f"{k} {v:.2f}" for k, v in r["mean_restriction_before_surge"].items())
            lines.append(
                f"- M2 {lv}: restriction before the surge {means}; "
                f"A+ > C > D: {r['order_aplus_gt_c_gt_d']}"
            )
    for lv, r in m["M3"].items():
        lines.append(
            f"- M3 {lv}: C wins {r['c_wins']}, D wins {r['d_wins']}, ties {r['ties']}; "
            f"sign test p {r['p_one_sided']:.4f}"
        )
    lines += ["", "Code versions in the input file (every line):", ""]
    lines += [
        f"- `{v['git_commit']}`: {v['lines']} lines, {v['dirty_lines']} from a dirty tree"
        for v in result["input_code_versions"]
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("episodes", type=Path, help="the confirmation run's episodes.jsonl")
    ap.add_argument("--name", required=True, help="output: results/analysis/<name>.json")
    ap.add_argument("--rows", type=Path, default=None, help="exploratory.replay output (M1, M2)")
    args = ap.parse_args(argv)
    if args.episodes.name != EPISODES_FILE:
        print(f"error: only {EPISODES_FILE} files can be analysed", file=sys.stderr)
        return 2
    exp, scen, agent = load_experiments(), load_scenarios(), load_agent()
    rows = None if args.rows is None else json.loads(args.rows.read_text())
    try:
        result = confirm(
            load([args.episodes]),
            exp,
            list(scen.families),
            exp.grid.primary_model,
            agent.search.rollout_budget,
            confirmation_seeds(exp),
            rows=rows,
        )
    except BackendErrorFallbackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result["inputs"] = [str(args.episodes), *([str(args.rows)] if args.rows else [])]
    out = Path("results") / "analysis" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(markdown(result))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
