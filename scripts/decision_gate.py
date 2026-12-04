"""Phase 2 decision-relevance gate (dev seeds only; SPEC.md v0.3 §13).

Run: python -m scripts.decision_gate [--world PATH] [--scenarios PATH] [--label NAME]
                                    [--base-policy a_plus|rule_controller|hold_plan]

Per family, on the dev seeds at the gate mismatch level, runs Variant A, the no-change
policy, C* and C, then checks the project owner's targets:
  * no-change: essential shortfall or >= 1 severe day in >= 60% of seeds;
  * C*: mean essential shortfall >= 70% lower than no-change (binary rate also reported);
  * within-decision spread between best and worst plan (median reported);
  * C* picks different plans across seeds and across families (over all decisions);
  * fixed-policy check (a recorded finding, not gating since the owner's Phase 2 decision):
    one family-blind plan, re-issued at every decision and selected on seeds 0-4 (best mean
    A-normalized score across families), compared with C* on seeds 5-9.
Also reports A, A+, C and C* on seeds 5-9 (score, spend, essential shortfall, C* vs A+).
Also reports C vs A (paired), day-90 storage, raw terms, normalized scores and C* decision
time. Writes results/gate_<label>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from agents.baselines import RuleController, make_a_plus, public_repair_catalog
from agents.search import FixedPlanPolicy, NoChangePolicy, SearchPolicy, fixed_plan_library
from counterfactual.branches import Plan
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
VARIANTS = ("A", "A+", "no_change", "best_fixed", "C", "C*")
EVAL_VARIANTS = ("A", "A+", "C", "C*")
BaseName = Literal["a_plus", "rule_controller", "hold_plan"]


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
    fixed_vs_cstar: float  # eval seeds: fixed mean raw score / C* mean raw score - 1
    fixed_eval_normalized: float  # eval seeds, / A's mean raw score on the eval seeds
    cstar_eval_normalized: float
    cstar_eval_spend_usd: float
    eval_summary: dict[str, VariantSummary]  # seeds 5-9, normalized by A on those seeds
    all_chosen_plans: dict[str, int]  # C* chosen plan id -> count over every decision
    c_vs_a_wins: int  # paired seeds where C's raw score < A's
    c_vs_a_losses: int
    cstar_decide_mean_s: float
    cstar_decide_p95_s: float
    variants: dict[str, VariantSummary]


def _episodes(
    family: str, seeds: Sequence[int], world: WorldConfig, scen: ScenariosConfig, level: str
) -> list[Episode]:
    return [make_episode(world, scen, family, level, s) for s in seeds]


def _run_all(
    eps: list[Episode], make: Callable[[Episode], Policy], obj: Objective, cap: float
) -> list[Run]:
    out: list[Run] = []
    for ep in eps:
        pol = make(ep)
        res = run_episode(ep, pol)
        t = obj.terms(res.records, res.final_state.spend_usd)
        out.append(Run(t, obj.score(t), res.final_state.storage_ml / cap, pol))
    return out


def _rule_controller(world: WorldConfig, agent: AgentConfig) -> RuleController:
    return RuleController(
        agent.rule_controller,
        public_repair_catalog(world),
        world.budget.initial_usd,
        world.repairs_max_concurrent,
    )


def select_fixed_plan(
    world: WorldConfig, scen: ScenariosConfig, agent: AgentConfig, exp: ExperimentsConfig
) -> tuple[Plan, dict[str, float]]:
    """The family-blind fixed plan with the best mean A-normalized score across families on
    the selection seeds. Returns it with every candidate's selection score."""
    obj = Objective.from_config(world, exp.objective)
    cap = world.reservoir.capacity_ml
    seeds = exp.gate.fixed_select_seeds
    plans = fixed_plan_library(
        agent.plan_library, [*(r.id for r in world.repairs), EMERGENCY_REPAIR_ID]
    )
    totals = dict.fromkeys((p.plan_id for p in plans), 0.0)
    for family in scen.families:
        eps = _episodes(family, seeds, world, scen, exp.gate_mismatch_level)
        a_ref = statistics.fmean(
            r.raw_score for r in _run_all(eps, lambda _e: _rule_controller(world, agent), obj, cap)
        )
        for plan in plans:
            runs = _run_all(eps, lambda _e, p=plan: FixedPlanPolicy(p), obj, cap)
            totals[plan.plan_id] += statistics.fmean(r.raw_score for r in runs) / a_ref
    scores = {k: v / len(scen.families) for k, v in totals.items()}
    best = min(plans, key=lambda p: (scores[p.plan_id], p.plan_id))
    return best, scores


def evaluate_family(
    family: str,
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
    fixed_plan: Plan,
    base_policy: BaseName,
) -> FamilyGate:
    seeds = exp.seeds.dev
    eps = _episodes(family, seeds, world, scen, exp.gate_mismatch_level)
    obj = Objective.from_config(world, exp.objective)
    cap = world.reservoir.capacity_ml

    def run_all(make: Callable[[Episode], Policy]) -> list[Run]:
        return _run_all(eps, make, obj, cap)

    def search(method: Literal["halving", "exhaustive"]) -> Callable[[Episode], Policy]:
        def base() -> Policy | None:
            if base_policy == "a_plus":
                return make_a_plus(agent.static_rule, world)
            if base_policy == "rule_controller":
                return _rule_controller(world, agent)
            return None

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
            base(),
            None if base_policy == "hold_plan" else world,
        )

    runs = {
        "A": run_all(lambda _ep: _rule_controller(world, agent)),
        "A+": run_all(lambda _ep: make_a_plus(agent.static_rule, world)),
        "no_change": run_all(lambda _ep: NoChangePolicy()),
        "best_fixed": run_all(lambda _ep: FixedPlanPolicy(fixed_plan)),
        "C": run_all(search("halving")),
        "C*": run_all(search("exhaustive")),
    }
    a_ref = statistics.fmean(r.raw_score for r in runs["A"])

    def summary(rs: list[Run], ref: float | None = None) -> VariantSummary:
        raw = statistics.fmean(r.raw_score for r in rs)
        return VariantSummary(
            normalized_score=normalize_to_reference(raw, ref if ref is not None else a_ref),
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

    def on_eval(v: str) -> list[Run]:
        return [r for s, r in zip(seeds, runs[v], strict=True) if s in exp.gate.fixed_eval_seeds]

    a_eval = statistics.fmean(r.raw_score for r in on_eval("A"))
    cstar_eval = statistics.fmean(r.raw_score for r in on_eval("C*"))
    fixed_eval = statistics.fmean(r.raw_score for r in on_eval("best_fixed"))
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
        fixed_vs_cstar=fixed_eval / cstar_eval - 1.0,
        fixed_eval_normalized=fixed_eval / a_eval,
        cstar_eval_normalized=cstar_eval / a_eval,
        cstar_eval_spend_usd=statistics.fmean(r.terms.spend_usd for r in on_eval("C*")),
        eval_summary={v: summary(on_eval(v), a_eval) for v in EVAL_VARIANTS},
        all_chosen_plans=dict(chosen_all.most_common()),
        c_vs_a_wins=sum(c.raw_score < a.raw_score for c, a in paired),
        c_vs_a_losses=sum(c.raw_score > a.raw_score for c, a in paired),
        cstar_decide_mean_s=statistics.fmean(times),
        cstar_decide_p95_s=float(np.percentile(np.asarray(times), 95)),
        variants={v: summary(runs[v]) for v in VARIANTS},
    )


def print_tables(
    label: str, rows: list[FamilyGate], exp: ExperimentsConfig, fixed_plan: Plan, base: str
) -> bool:
    g = exp.gate
    print(
        f"\n=== decision-relevance gate: {label} (dev seeds, {exp.gate_mismatch_level}, "
        f"rollout base policy: {base}) ==="
    )
    print(
        f"{'family':<13} {'no-change fail':>14} {'C* ess cut':>11} {'C* ess-ok':>9} "
        f"{'spread':>7} {'distinct':>9} {'fixed vs C* (seeds 5-9)':>24}"
    )
    ok_all = True
    fixed_ok = 0
    for r in rows:
        checks = [
            r.no_change_failure_frac >= g.no_change_failure_frac_min,
            r.cstar_essential_reduction >= g.cstar_essential_reduction_min,
            len(r.all_chosen_plans) >= g.min_distinct_best_plans,
        ]
        margin_ok = r.fixed_vs_cstar >= g.fixed_policy_margin_min
        fixed_ok += margin_ok
        ok_all &= all(checks)
        m = ["PASS" if c else "FAIL" for c in checks]
        print(
            f"{r.family:<13} {r.no_change_failure_frac:>8.0%} {m[0]} "
            f"{r.cstar_essential_reduction:>5.0%} {m[1]} {r.cstar_essential_ok_frac:>9.0%} "
            f"{r.median_spread:>7.4f} {len(r.all_chosen_plans):>4} {m[2]} "
            f"{r.fixed_vs_cstar:>+15.1%} {'meets' if margin_ok else 'misses'}"
        )
    fixed_pass = fixed_ok >= g.fixed_policy_min_families
    print(
        f"fixed-policy check (finding, not gating): C* beats '{fixed_plan.plan_id}' "
        f"(selected on seeds "
        f"{g.fixed_select_seeds}) by >= {g.fixed_policy_margin_min:.0%} in {fixed_ok}/"
        f"{len(rows)} families (need {g.fixed_policy_min_families}): "
        f"{'PASS' if fixed_pass else 'FAIL'}"
    )
    modal = {next(iter(r.all_chosen_plans)) for r in rows}
    across = len(modal) > 1
    ok_all &= across
    print(f"modal C* plan (all decisions) differs across families: {across} {sorted(modal)}")
    print(f"GATE (decision relevance): {'PASS' if ok_all else 'FAIL'}")

    print("\nseeds 5-9 (A = 1.00 on these seeds): score | spend $M | essential shortfall ML")
    print(f"{'family':<13} " + " ".join(f"{v:>22}" for v in EVAL_VARIANTS) + "   C* vs A+")
    for r in rows:
        cells = " ".join(
            f"{x.normalized_score:>7.3f} {x.terms.spend_usd / 1e6:>6.2f} "
            f"{x.terms.unmet_essential_ml:>7.1f}"
            for x in (r.eval_summary[v] for v in EVAL_VARIANTS)
        )
        cs, ap = r.eval_summary["C*"].raw_score, r.eval_summary["A+"].raw_score
        print(f"{r.family:<13} {cells}   {cs / ap - 1:+.1%}")

    print("\nseeds 5-9 (A = 1.00 on these seeds): fixed | C* | C* spend $M")
    for r in rows:
        print(
            f"{r.family:<13} {r.fixed_eval_normalized:>7.3f} {r.cstar_eval_normalized:>7.3f} "
            f"{r.cstar_eval_spend_usd / 1e6:>8.2f}"
        )

    print("\nC* chosen plans over all decisions (top 6) | median spread / A mean score")
    for r in rows:
        total = sum(r.all_chosen_plans.values())
        top = ", ".join(f"{k} {v / total:.0%}" for k, v in list(r.all_chosen_plans.items())[:6])
        print(f"{r.family:<13} {top}  | {r.median_spread_vs_a:.3f}")

    print("\nall dev seeds: normalized score (A = 1.00) | day-90 storage | ess ML | spend $M")
    print(f"{'family':<13} {'variant':<10} {'score':>7} {'day-90':>7} {'ess ML':>7} {'spend':>6}")
    for r in rows:
        for v in VARIANTS:
            x = r.variants[v]
            print(
                f"{r.family:<13} {v:<10} {x.normalized_score:>7.3f} "
                f"{x.storage_day90_frac:>7.1%} {x.terms.unmet_essential_ml:>7.1f} "
                f"{x.terms.spend_usd / 1e6:>6.2f}"
            )
        print(f"{'':<13} C vs A (W/L): {r.c_vs_a_wins}/{r.c_vs_a_losses}")

    print("\nraw terms (dev means): disc ML | curtailed ML | severe d | sat loss | reserve def")
    for r in rows:
        for v in VARIANTS:
            t = r.variants[v].terms
            print(
                f"{r.family:<13} {v:<10} {t.unmet_discretionary_ml:>8.1f} "
                f"{t.curtailed_discretionary_ml:>8.0f} {t.severe_shortage_days:>6.1f} "
                f"{t.satisfaction_loss:>6.3f} {t.terminal_reserve_deficit_ml:>6.0f}"
            )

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
    ap.add_argument(
        "--base-policy", choices=["a_plus", "rule_controller", "hold_plan"], default=None
    )
    args = ap.parse_args()
    world, scen = load_world(args.world), load_scenarios(args.scenarios)
    agent, exp = load_agent(), load_experiments()
    base: BaseName = args.base_policy or agent.search.rollout_base_policy
    fixed_plan, selection = select_fixed_plan(world, scen, agent, exp)
    top = sorted(selection.items(), key=lambda kv: kv[1])[:5]
    print(
        "fixed-plan selection (mean A-normalized score, seeds 0-4, all families): "
        + ", ".join(f"{k} {v:.3f}" for k, v in top)
    )
    rows = [evaluate_family(f, world, scen, agent, exp, fixed_plan, base) for f in scen.families]
    passed = print_tables(args.label, rows, exp, fixed_plan, base)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"gate_{args.label}.json"
    out.write_text(
        json.dumps(
            {
                "label": args.label,
                "passed": passed,
                "rollout_base_policy": base,
                "fixed_plan": fixed_plan.plan_id,
                "fixed_selection_scores": selection,
                "families": [asdict(r) for r in rows],
            }
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
