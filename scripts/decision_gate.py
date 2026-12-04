"""Phase 2 decision-relevance gate (dev seeds only; SPEC.md v0.3 §13).

Run: python -m scripts.decision_gate [--world PATH] [--scenarios PATH] [--label NAME]

Per family, on the dev seeds at the gate mismatch level, runs Variant A, the no-change
policy, C* and C, then checks the project owner's targets:
  * no-change: essential shortfall or >= 1 severe day in >= 60% of seeds;
  * C*: mean essential shortfall >= 70% lower than no-change (binary rate also reported);
  * within-decision spread between best and worst plan (median reported);
  * C* picks different plans across seeds and across families (over all decisions);
  * the best fixed policy (one plan re-issued at every decision, chosen per family on the
    dev seeds) scores at least 15% worse than C*.
Also reports C vs A (paired), day-90 storage, raw terms, normalized scores and C* decision
time. Writes results/gate_<label>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from agents.baselines import RuleController, public_repair_catalog
from agents.search import FixedPlanPolicy, NoChangePolicy, SearchPolicy, fixed_plan_library
from counterfactual.evaluate import (
    ESSENTIAL_TOL_ML,
    Objective,
    Terms,
    mean_terms,
    normalize_to_reference,
)
from simulation.config import (
    EMERGENCY_REPAIR_ID,
    AgentConfig,
    ExperimentsConfig,
    ScenariosConfig,
    WorldConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.forecast import Forecaster
from simulation.runner import Episode, Policy, make_episode, run_episode

RESULTS = Path(__file__).resolve().parent.parent / "results"
VARIANTS = ("A", "no_change", "best_fixed", "C", "C*")


@dataclass(frozen=True)
class Run:
    terms: Terms
    raw_score: float
    storage_day90_frac: float
    policy: Policy


@dataclass(frozen=True)
class VariantSummary:
    normalized_score: float  # mean raw score / Variant A mean raw score
    raw_score: float
    storage_day90_frac: float
    essential_shortfall_seed_frac: float
    terms: Terms


@dataclass(frozen=True)
class FamilyGate:
    family: str
    no_change_failure_frac: float
    cstar_essential_reduction: float
    cstar_essential_ok_frac: float
    median_spread: float  # raw objective units
    median_spread_vs_a: float  # median spread / Variant A mean raw score (comparable to v0.2)
    median_baseline_gap: float
    distinct_first_best: int
    first_best_plans: tuple[str, ...]
    best_fixed_plan: str
    fixed_vs_cstar: float  # best fixed mean raw score / C* mean raw score - 1
    all_chosen_plans: dict[str, int]  # C* chosen plan id -> count over every decision
    c_vs_a_wins: int  # paired seeds where C's raw score < A's
    c_vs_a_losses: int
    cstar_decide_mean_s: float
    cstar_decide_p95_s: float
    variants: dict[str, VariantSummary]


def evaluate_family(
    family: str,
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
) -> FamilyGate:
    seeds = exp.seeds.dev
    eps = [make_episode(world, scen, family, exp.gate_mismatch_level, s) for s in seeds]
    obj = Objective.from_config(world, exp.objective)
    cap = world.reservoir.capacity_ml

    def run_all(make: Callable[[Episode], Policy]) -> list[Run]:
        out: list[Run] = []
        for ep in eps:
            pol = make(ep)
            res = run_episode(ep, pol)
            t = obj.terms(res.records, res.final_state.spend_usd)
            out.append(Run(t, obj.score(t), res.final_state.storage_ml / cap, pol))
        return out

    def search(method: Literal["halving", "exhaustive"]) -> Callable[[Episode], Policy]:
        return lambda ep: SearchPolicy(
            method,
            ep.planning_model,
            Forecaster(ep.forecast_model, ep.seed),
            agent.search,
            agent.plan_library,
            obj,
            world.planning_horizon_days,
            world.episode_days,
            ep.config_hash,
        )

    fixed_ids = [r.id for r in world.repairs] + [EMERGENCY_REPAIR_ID]
    fixed_runs: dict[str, list[Run]] = {}
    for plan in fixed_plan_library(agent.plan_library, fixed_ids):
        fixed_runs[plan.plan_id] = run_all(lambda _ep, p=plan: FixedPlanPolicy(p))
    best_fixed_id = min(
        fixed_runs, key=lambda k: (statistics.fmean(r.raw_score for r in fixed_runs[k]), k)
    )
    best_fixed = fixed_runs[best_fixed_id]

    runs = {
        "A": run_all(
            lambda _ep: RuleController(
                agent.rule_controller,
                public_repair_catalog(world),
                world.budget.initial_usd,
                world.repairs_max_concurrent,
            )
        ),
        "no_change": run_all(lambda _ep: NoChangePolicy()),
        "best_fixed": best_fixed,
        "C": run_all(search("halving")),
        "C*": run_all(search("exhaustive")),
    }
    a_ref = statistics.fmean(r.raw_score for r in runs["A"])

    def summary(rs: list[Run]) -> VariantSummary:
        raw = statistics.fmean(r.raw_score for r in rs)
        return VariantSummary(
            normalized_score=normalize_to_reference(raw, a_ref),
            raw_score=raw,
            storage_day90_frac=statistics.fmean(r.storage_day90_frac for r in rs),
            essential_shortfall_seed_frac=sum(
                r.terms.unmet_essential_ml > ESSENTIAL_TOL_ML for r in rs
            )
            / len(rs),
            terms=mean_terms([r.terms for r in rs]),
        )

    spreads: list[float] = []
    gaps: list[float] = []
    first_best: list[str] = []
    chosen_all: Counter[str] = Counter()
    times: list[float] = []
    n = agent.search.forecast_samples
    for r in runs["C*"]:
        assert isinstance(r.policy, SearchPolicy)
        for i, rep in enumerate(r.policy.reports):
            by_id = {e.plan_id: e.mean for e in rep.evaluations if e.n_samples == n}
            best = min(by_id.values())
            spreads.append(max(by_id.values()) - best)
            gaps.append(next(iter(by_id.values())) - best)  # library order: baseline first
            times.append(rep.decide_seconds)
            chosen_all[rep.chosen_plan_id] += 1
            if i == 0:
                first_best.append(rep.chosen_plan_id)

    nc_unmet = statistics.fmean(r.terms.unmet_essential_ml for r in runs["no_change"])
    cs_unmet = statistics.fmean(r.terms.unmet_essential_ml for r in runs["C*"])
    reduction = 1.0 - cs_unmet / nc_unmet if nc_unmet > ESSENTIAL_TOL_ML else 1.0
    paired = list(zip(runs["C"], runs["A"], strict=True))
    cstar_raw = statistics.fmean(r.raw_score for r in runs["C*"])
    fixed_raw = statistics.fmean(r.raw_score for r in best_fixed)
    return FamilyGate(
        family=family,
        no_change_failure_frac=sum(
            r.terms.unmet_essential_ml > ESSENTIAL_TOL_ML or r.terms.severe_shortage_days >= 1
            for r in runs["no_change"]
        )
        / len(seeds),
        cstar_essential_reduction=reduction,
        cstar_essential_ok_frac=sum(
            r.terms.unmet_essential_ml <= ESSENTIAL_TOL_ML for r in runs["C*"]
        )
        / len(seeds),
        median_spread=statistics.median(spreads),
        median_spread_vs_a=statistics.median(spreads) / a_ref,
        median_baseline_gap=statistics.median(gaps),
        distinct_first_best=len(set(first_best)),
        first_best_plans=tuple(first_best),
        best_fixed_plan=best_fixed_id,
        fixed_vs_cstar=fixed_raw / cstar_raw - 1.0,
        all_chosen_plans=dict(chosen_all.most_common()),
        c_vs_a_wins=sum(c.raw_score < a.raw_score for c, a in paired),
        c_vs_a_losses=sum(c.raw_score > a.raw_score for c, a in paired),
        cstar_decide_mean_s=statistics.fmean(times),
        cstar_decide_p95_s=float(np.percentile(np.asarray(times), 95)),
        variants={v: summary(runs[v]) for v in VARIANTS},
    )


def print_tables(label: str, rows: list[FamilyGate], exp: ExperimentsConfig) -> bool:
    g = exp.gate
    print(f"\n=== decision-relevance gate: {label} (dev seeds, {exp.gate_mismatch_level}) ===")
    print(
        f"{'family':<13} {'no-change fail':>14} {'C* ess cut':>11} {'C* ess-ok':>9} "
        f"{'spread':>7} {'base gap':>8} {'distinct':>9} {'fixed vs C*':>13}"
    )
    ok_all = True
    for r in rows:
        checks = [
            r.no_change_failure_frac >= g.no_change_failure_frac_min,
            r.cstar_essential_reduction >= g.cstar_essential_reduction_min,
            len(r.all_chosen_plans) >= g.min_distinct_best_plans,
            r.fixed_vs_cstar >= g.fixed_policy_margin_min,
        ]
        ok_all &= all(checks)
        m = ["PASS" if c else "FAIL" for c in checks]
        print(
            f"{r.family:<13} {r.no_change_failure_frac:>8.0%} {m[0]} "
            f"{r.cstar_essential_reduction:>5.0%} {m[1]} {r.cstar_essential_ok_frac:>9.0%} "
            f"{r.median_spread:>7.4f} {r.median_baseline_gap:>8.4f} "
            f"{len(r.all_chosen_plans):>4} {m[2]} {r.fixed_vs_cstar:>+7.1%} {m[3]}"
        )
    # distinct plans are counted over all decisions (owner decision, v0.3)
    modal = {next(iter(r.all_chosen_plans)) for r in rows}
    across = len(modal) > 1
    ok_all &= across
    print(f"modal C* plan (all decisions) differs across families: {across} {sorted(modal)}")
    first = {Counter(r.first_best_plans).most_common(1)[0][0] for r in rows}
    print(f"  (info) modal first-decision plans: {sorted(first)}")
    print(
        "best fixed plan per family: " + ", ".join(f"{r.family} {r.best_fixed_plan}" for r in rows)
    )
    print(f"GATE (owner targets): {'PASS' if ok_all else 'FAIL'}")
    print("\nC* chosen plans over all decisions (top 6) | median spread / A mean score")
    for r in rows:
        total = sum(r.all_chosen_plans.values())
        top = ", ".join(f"{k} {v / total:.0%}" for k, v in list(r.all_chosen_plans.items())[:6])
        print(f"{r.family:<13} {top}  | {r.median_spread_vs_a:.3f}")

    print("\nnormalized score (A = 1.00, lower is better) | day-90 storage (% of capacity)")
    print(
        f"{'family':<13} "
        + " ".join(f"{v:>9}" for v in VARIANTS)
        + "  | "
        + " ".join(f"{v:>9}" for v in VARIANTS)
        + "   C vs A (W/L)"
    )
    for r in rows:
        sc = " ".join(f"{r.variants[v].normalized_score:>9.3f}" for v in VARIANTS)
        st = " ".join(f"{r.variants[v].storage_day90_frac:>8.1%}" for v in VARIANTS)
        print(f"{r.family:<13} {sc}  | {st}   {r.c_vs_a_wins}/{r.c_vs_a_losses}")

    print(
        "\nraw terms (dev-seed means): ess ML | disc ML | curtailed ML | spend $M | severe d"
        " | sat loss"
        " | reserve deficit ML"
    )
    for r in rows:
        for v in VARIANTS:
            t = r.variants[v].terms
            cols = (
                f"{t.unmet_essential_ml:>8.1f} {t.unmet_discretionary_ml:>8.1f} "
                f"{t.curtailed_discretionary_ml:>8.0f} {t.spend_usd / 1e6:>8.2f} "
                f"{t.severe_shortage_days:>8.1f} "
                f"{t.satisfaction_loss:>8.3f} {t.terminal_reserve_deficit_ml:>8.0f}"
            )
            print(f"{r.family:<13} {v:<9} {cols}")

    print(
        "\nC* decision time (s): "
        + ", ".join(
            f"{r.family} mean {r.cstar_decide_mean_s:.2f} / p95 {r.cstar_decide_p95_s:.2f}"
            for r in rows
        )
    )
    return ok_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=Path, default=None)
    ap.add_argument("--scenarios", type=Path, default=None)
    ap.add_argument("--label", default="current")
    args = ap.parse_args()
    world, scen = load_world(args.world), load_scenarios(args.scenarios)
    agent, exp = load_agent(), load_experiments()
    rows = [evaluate_family(f, world, scen, agent, exp) for f in scen.families]
    passed = print_tables(args.label, rows, exp)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"gate_{args.label}.json"
    out.write_text(
        json.dumps({"label": args.label, "passed": passed, "families": [asdict(r) for r in rows]})
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
