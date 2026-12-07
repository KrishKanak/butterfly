"""Pre-registered primary analysis and secondary tables (SPEC v0.4 §9.1, §9.6).

Primary: Variant D vs Variant C, paired by (family, seed), on scores normalized by Variant
A's development-seed mean raw score for the same family and mismatch level. Reported: the
mean paired difference D - C (negative = D better) with a 95% percentile bootstrap interval,
stratified by family (each resample draws each family's pairs with replacement, within the
family), 10,000 resamples from a fixed seed; win/tie/loss counts with ties only on exact
equality of the raw scores. Sensitivity: the same without pairs whose D episode timed out.
Per family: normalized and raw (unnormalized) results, and A+ alongside. Every number comes
from the result lines; incomplete pairing is an error unless explicitly allowed (pilots).

    python -m experiments.analysis results/experiments/<run>/episodes.jsonl --seeds dev:1-2 \\
        --arm claude-sonnet-5-5 --allow-incomplete --name pilot-4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from counterfactual.evaluate import Objective
from experiments.grid import (
    EPISODES_FILE,
    LLM_VARIANTS,
    NO_ARM,
    EpisodeKey,
    confirmation_seeds,
    held_out_seeds,
    parse_seeds,
)
from experiments.policies import rule_controller
from simulation.config import (
    AnalysisConfig,
    ExperimentsConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.runner import make_episode, run_episode

Pair = tuple[str, int]  # family, seed


class IncompletePairingError(ValueError):
    """Some (family, seed) has only one of the two compared variants."""


# --------------------------------------------------------------------------- reference


def a_reference(families: Sequence[str], mismatch: str, exp: ExperimentsConfig) -> dict[str, float]:
    """Variant A's mean raw score on the development seeds, per family (the normalizer)."""
    world, scen, agent = load_world(), load_scenarios(), load_agent()
    obj = Objective.from_config(world, exp.objective)
    out: dict[str, float] = {}
    for family in families:
        scores: list[float] = []
        for seed in exp.seeds.dev:
            res = run_episode(
                make_episode(world, scen, family, mismatch, seed), rule_controller(world, agent)
            )
            scores.append(obj.score(obj.terms(res.records, res.final_state.spend_usd)))
        out[family] = statistics.fmean(scores)
    return out


# --------------------------------------------------------------------------- statistics


@dataclass(frozen=True)
class Comparison:
    """Paired comparison ``x`` vs ``y`` (diff = x - y; negative = x better)."""

    n: int
    mean_diff: float  # normalized
    ci_low: float
    ci_high: float
    wins: int  # x strictly better (lower raw score)
    ties: int  # exactly equal raw scores
    losses: int
    mean_raw_diff: float

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def stratified_bootstrap_ci(
    diffs_by_family: dict[str, np.ndarray], cfg: AnalysisConfig, seed: int | Sequence[int]
) -> tuple[float, float]:
    """Percentile interval of the pooled mean difference; each resample draws each family's
    pairs with replacement within the family (so every resample keeps the family sizes)."""
    rng = np.random.default_rng(seed)
    total = sum(len(d) for d in diffs_by_family.values())
    sums = np.zeros(cfg.bootstrap_resamples)
    for family in sorted(diffs_by_family):
        d = diffs_by_family[family]
        idx = rng.integers(0, len(d), size=(cfg.bootstrap_resamples, len(d)))
        sums += d[idx].sum(axis=1)
    alpha = (1.0 - cfg.ci_level) / 2.0
    lo, hi = np.quantile(sums / total, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def compare(
    x: dict[Pair, dict[str, Any]],
    y: dict[Pair, dict[str, Any]],
    ref: dict[str, float],
    cfg: AnalysisConfig,
    seed: int | Sequence[int],
) -> Comparison:
    pairs = sorted(x)
    by_family: dict[str, list[float]] = defaultdict(list)
    raw: list[float] = []
    wins = ties = losses = 0
    for p in pairs:
        a, b = x[p]["raw_score"], y[p]["raw_score"]
        by_family[p[0]].append(a / ref[p[0]] - b / ref[p[0]])
        raw.append(a - b)
        wins += a < b
        ties += a == b
        losses += a > b
    arrays = {f: np.asarray(v) for f, v in by_family.items()}
    diffs = np.concatenate(list(arrays.values()))
    lo, hi = stratified_bootstrap_ci(arrays, cfg, seed)
    return Comparison(
        len(pairs), float(diffs.mean()), lo, hi, wins, ties, losses, statistics.fmean(raw)
    )


# --------------------------------------------------------------------------- selection


def load(paths: Sequence[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in paths:
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def select(
    episodes: list[dict[str, Any]],
    variant: str,
    arm: str,
    mismatch: str,
    budget: int | None,
    seeds: set[int],
) -> dict[Pair, dict[str, Any]]:
    """One episode per (family, seed); a duplicate key is an error (never silently chosen)."""
    out: dict[Pair, dict[str, Any]] = {}
    for e in episodes:
        k = EpisodeKey.of(e)
        if (
            k.variant == variant
            and k.arm == arm
            and k.mismatch == mismatch
            and k.seed in seeds
            and (budget is None or k.rollout_budget == budget)
        ):
            p = (k.family, k.seed)
            if p in out:
                raise ValueError(f"two {variant} episodes for {p}")
            out[p] = e
    return out


def paired(
    x: dict[Pair, dict[str, Any]], y: dict[Pair, dict[str, Any]], allow_incomplete: bool
) -> tuple[dict[Pair, dict[str, Any]], dict[Pair, dict[str, Any]], list[Pair]]:
    """The common pairs; also checks that each pair is the same episode (world config hash)."""
    missing = sorted(set(x) ^ set(y))
    if missing and not allow_incomplete:
        raise IncompletePairingError(f"unpaired (family, seed): {missing}")
    common = sorted(set(x) & set(y))
    for p in common:
        if x[p]["config_hash"] != y[p]["config_hash"]:
            raise ValueError(f"pair {p} was played on different world configs")
    return {p: x[p] for p in common}, {p: y[p] for p in common}, missing


def _one(values: set[Any], what: str) -> Any:
    if len(values) > 1:
        raise ValueError(f"episodes mix several {what}: {sorted(values)}")
    return next(iter(values), None)


# --------------------------------------------------------------------------- analysis


def analyse(
    episodes: list[dict[str, Any]],
    exp: ExperimentsConfig,
    families: Sequence[str],
    arm: str,
    mismatch: str,
    budget: int,
    seeds: Sequence[int],
    allow_incomplete: bool = False,
    ref: dict[str, float] | None = None,
) -> dict[str, Any]:
    cfg = exp.analysis
    seed_set = set(seeds)
    ref = ref or a_reference(families, mismatch, exp)
    d = select(episodes, "D", arm, mismatch, budget, seed_set)
    c = select(episodes, "C", NO_ARM, mismatch, budget, seed_set)
    d, c, missing = paired(d, c, allow_incomplete)
    if not d:
        raise ValueError("no D/C pairs to analyse")
    hashes = _one({e["decision_config_hash"] for e in d.values()}, "D decision configs")
    primary = compare(d, c, ref, cfg, cfg.bootstrap_seed)
    kept = [p for p in d if not d[p]["timed_out"]]
    sensitivity = (
        compare({p: d[p] for p in kept}, {p: c[p] for p in kept}, ref, cfg, cfg.bootstrap_seed)
        if kept
        else None
    )
    aplus = select(episodes, "A+", NO_ARM, mismatch, None, seed_set)
    per_family: dict[str, Any] = {}
    for i, f in enumerate(families):
        fd = {p: e for p, e in d.items() if p[0] == f}
        if not fd:
            continue
        fc = {p: c[p] for p in fd}
        cmp = compare(fd, fc, ref, cfg, [cfg.bootstrap_seed, i])
        row: dict[str, Any] = {
            "pairs": len(fd),
            "timed_out": sum(e["timed_out"] for e in fd.values()),
            "a_reference_raw": ref[f],
            "D_vs_C": cmp.as_dict(),
            "raw_mean": {"D": _mean(fd, "raw_score"), "C": _mean(fc, "raw_score")},
            "normalized_mean": {
                "D": _mean(fd, "raw_score") / ref[f],
                "C": _mean(fc, "raw_score") / ref[f],
            },
            "raw_terms_mean": {"D": _terms(fd), "C": _terms(fc)},
        }
        fa = {p: aplus[p] for p in fd if p in aplus}
        if fa:
            row["raw_mean"]["A+"] = _mean(fa, "raw_score")
            row["normalized_mean"]["A+"] = _mean(fa, "raw_score") / ref[f]
            row["raw_terms_mean"]["A+"] = _terms(fa)
            row["A+_pairs"] = len(fa)
        per_family[f] = row
    test, confirm = set(held_out_seeds(exp)), set(confirmation_seeds(exp))
    label = (
        "test"
        if seed_set <= test
        else "confirmation"
        if seed_set <= confirm
        else "dev (NOT RESULTS: development seeds)"
    )
    return {
        "analysis": "D vs C, paired by (family, seed), A-normalized (SPEC v0.4 §9.1)",
        "seed_set": label,
        "arm": arm,
        "mismatch": mismatch,
        "rollout_budget": budget,
        "config": cfg.model_dump(),
        "d_decision_config_hash": hashes,
        "git_commits": sorted({str(e.get("git_commit")) for e in [*d.values(), *c.values()]}),
        "input_code_versions": code_versions(episodes),
        "a_reference": {"seeds": list(exp.seeds.dev), "mean_raw_by_family": ref},
        "unpaired": [list(p) for p in missing],
        "primary": primary.as_dict(),
        "sensitivity_without_timed_out": None if sensitivity is None else sensitivity.as_dict(),
        "timed_out_pairs": [list(p) for p in d if d[p]["timed_out"]],
        "per_family": per_family,
        "llm_rates": llm_rates(episodes, seed_set, mismatch),
    }


def _mean(eps: dict[Pair, dict[str, Any]], field: str) -> float:
    return statistics.fmean(e[field] for e in eps.values())


def _terms(eps: dict[Pair, dict[str, Any]]) -> dict[str, float]:
    keys = next(iter(eps.values()))["terms"].keys()
    return {k: statistics.fmean(e["terms"][k] for e in eps.values()) for k in keys}


def llm_rates(
    episodes: list[dict[str, Any]], seeds: set[int], mismatch: str
) -> list[dict[str, Any]]:
    """Per arm, variant, budget and family: fallback, timeout and retry rates, calls,
    attempts, tokens, time and cost per episode (SPEC §9.3: reported separately)."""
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        if e["variant"] in LLM_VARIANTS and e["seed"] in seeds and e["mismatch"] == mismatch:
            groups[(e["arm"], e["variant"], e["rollout_budget"], e["family"])].append(e)
    rows: list[dict[str, Any]] = []
    for (arm, v, b, f), eps in sorted(groups.items()):
        dec = sum(e["decisions"] for e in eps)
        calls = sum(e["llm_calls"] for e in eps)
        rows.append(
            {
                "arm": arm,
                "variant": v,
                "rollout_budget": b,
                "family": f,
                "episodes": len(eps),
                "fallback_rate": sum(e["fallbacks"] for e in eps) / max(dec, 1),
                "timed_out_episodes": sum(e["timed_out"] for e in eps),
                "invalid_call_rate": sum(e["invalid_calls"] for e in eps) / max(calls, 1),
                "retried_call_rate": sum(e["retried_calls"] for e in eps) / max(calls, 1),
                "attempt_timeouts": sum(e["attempt_timeouts"] for e in eps),
                "calls_per_episode": calls / len(eps),
                "attempts_per_episode": sum(e["attempts"] for e in eps) / len(eps),
                "tokens_per_episode": sum(
                    e["input_tokens"]
                    + e["cache_write_tokens"]
                    + e["cache_read_tokens"]
                    + e["output_tokens"]
                    for e in eps
                )
                / len(eps),
                "wall_s_per_episode": statistics.fmean(e["wall_s"] for e in eps),
                "cost_usd_per_episode": statistics.fmean(e["cost_usd"] for e in eps),
                "unconfirmed_usd": sum(e["unconfirmed_usd"] for e in eps),
                "rollouts_per_episode": statistics.fmean(e["rollouts_used"] for e in eps),
            }
        )
    return rows


def code_versions(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every git commit in the input files (all lines, not only the analysed pairs), with
    its line count and how many of those lines came from a dirty tree."""
    lines: Counter[str] = Counter()
    dirty: Counter[str] = Counter()
    for e in episodes:
        commit = str(e.get("git_commit"))
        lines[commit] += 1
        dirty[commit] += bool(e.get("git_dirty"))
    return [{"git_commit": k, "lines": lines[k], "dirty_lines": dirty[k]} for k in sorted(lines)]


# --------------------------------------------------------------------------- report


def markdown(result: dict[str, Any]) -> str:
    p = result["primary"]
    lines = [
        f"## D vs C ({result['arm']}, {result['mismatch']} mismatch, "
        f"budget {result['rollout_budget']}; {result['seed_set']})",
        "",
        "Normalized by Variant A's dev-seed mean (A = 1.0); diff = D - C, negative = D better.",
        "",
        "| set | pairs | mean diff | 95% CI | W / T / L | mean raw diff |",
        "|---|---|---|---|---|---|",
        _row("primary", p),
    ]
    s = result["sensitivity_without_timed_out"]
    if s is not None:
        lines.append(_row("without timed-out pairs", s))
    lines += [
        "",
        "| family | pairs | timed out | mean diff | 95% CI | W / T / L "
        "| raw D | raw C | raw A+ | norm D | norm C | norm A+ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f, r in result["per_family"].items():
        c = r["D_vs_C"]
        raw, norm = r["raw_mean"], r["normalized_mean"]
        lines.append(
            f"| {f} | {r['pairs']} | {r['timed_out']} | {c['mean_diff']:+.4f} | "
            f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | "
            f"{c['wins']} / {c['ties']} / {c['losses']} | "
            f"{raw['D']:.4f} | {raw['C']:.4f} | {_fmt(raw.get('A+'))} | "
            f"{norm['D']:.3f} | {norm['C']:.3f} | {_fmt(norm.get('A+'), 3)} |"
        )
    lines += ["", "Code versions in the input files (every line):", ""]
    lines += [
        f"- `{v['git_commit']}`: {v['lines']} lines, {v['dirty_lines']} from a dirty tree"
        for v in result["input_code_versions"]
    ]
    return "\n".join(lines)


def _row(name: str, c: dict[str, Any]) -> str:
    return (
        f"| {name} | {c['n']} | {c['mean_diff']:+.4f} | "
        f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | "
        f"{c['wins']} / {c['ties']} / {c['losses']} | {c['mean_raw_diff']:+.4f} |"
    )


def _fmt(x: float | None, digits: int = 4) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("episodes", type=Path, nargs="+", help="episodes.jsonl files")
    ap.add_argument("--name", required=True, help="output: results/analysis/<name>.json")
    ap.add_argument("--seeds", default="test")
    ap.add_argument("--arm", default=None, help="default: the primary model")
    ap.add_argument("--mismatch", default=None, help="default: the primary level")
    ap.add_argument("--budget", type=int, default=None, help="default: the configured budget")
    ap.add_argument("--allow-incomplete", action="store_true", help="pilots only")
    args = ap.parse_args(argv)
    wrong = [str(p) for p in args.episodes if p.name != EPISODES_FILE]
    if wrong:
        # Archives (archived_*.jsonl) and backups next to a run's results must never be
        # analysed by mistake: only a run's live episodes file is accepted.
        print(f"error: only {EPISODES_FILE} files can be analysed; got {wrong}", file=sys.stderr)
        return 2
    exp, scen, agent = load_experiments(), load_scenarios(), load_agent()
    result = analyse(
        load(args.episodes),
        exp,
        list(scen.families),
        args.arm or exp.grid.primary_model,
        args.mismatch or exp.grid.primary_mismatch,
        args.budget or agent.search.rollout_budget,
        parse_seeds(args.seeds, exp),
        args.allow_incomplete,
    )
    result["inputs"] = [str(p) for p in args.episodes]
    out = Path("results") / "analysis" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(markdown(result))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
