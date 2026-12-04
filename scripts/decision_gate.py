"""Phase 2 decision-relevance gate (dev seeds only).

Run: python -m scripts.decision_gate [--world PATH] [--scenarios PATH] [--label NAME]

Per family, on the dev seeds at the gate mismatch level:
  1. Variant A episodes -> per-term objective scales (SPEC.md §9.2 normalization);
  2. no-change policy: share of seeds with an essential shortfall or >= 1 severe day;
  3. C*: share of seeds with no essential shortfall; per-decision best/worst plan spread;
     distinct first-decision best plans across seeds;
  4. C: mean episode objective vs Variant A (the SPEC.md §13 gate, reported for reference).
Writes results/gate_<label>.json (git-ignored).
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

from agents.baselines import RuleController, public_repair_catalog
from agents.search import NoChangePolicy, SearchPolicy
from counterfactual.evaluate import (
    ESSENTIAL_TOL_ML,
    Terms,
    build_normalizer,
    objective,
    terms_from_records,
)
from simulation.config import (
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
from simulation.runner import Episode, EpisodeResult, Policy, make_episode, run_episode

RESULTS = Path(__file__).resolve().parent.parent / "results"


@dataclass(frozen=True)
class FamilyGate:
    family: str
    no_change_failure_frac: float
    cstar_essential_ok_frac: float
    median_spread: float  # worst - best plan mean objective, per C* decision
    median_baseline_gap: float  # no-change baseline - best, per C* decision
    distinct_first_best: int
    first_best_plans: tuple[str, ...]
    a_score: float
    c_score: float
    cstar_score: float
    a_unmet_essential_ml: float
    no_change_unmet_essential_ml: float
    cstar_unmet_essential_ml: float


def _episode_terms(ep: Episode, res: EpisodeResult) -> Terms:
    return terms_from_records(
        res.records,
        res.final_state.spend_usd,
        ep.params.capacity_ml,
        ep.world_cfg.severe_shortage_storage_frac,
    )


def evaluate_family(
    family: str,
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
) -> FamilyGate:
    level = exp.gate_mismatch_level
    seeds = exp.seeds.dev
    eps = [make_episode(world, scen, family, level, s) for s in seeds]
    weights = exp.objective.weights

    def run_all(make: Callable[[Episode], Policy]) -> list[tuple[Terms, Policy]]:
        out: list[tuple[Terms, Policy]] = []
        for ep in eps:
            pol = make(ep)
            out.append((_episode_terms(ep, run_episode(ep, pol)), pol))
        return out

    a_runs = run_all(
        lambda ep: RuleController(
            agent.rule_controller,
            public_repair_catalog(world, scen.families[family]),
            world.budget.initial_usd,
            world.repairs_max_concurrent,
        )
    )
    scale = build_normalizer([t for t, _ in a_runs], exp.objective.normalizer_floors)

    def search(method: Literal["halving", "exhaustive"]) -> Callable[[Episode], Policy]:
        return lambda ep: SearchPolicy(
            method,
            ep.planning_model,
            Forecaster(ep.planning_model, ep.seed),
            agent.search,
            agent.plan_library,
            weights,
            scale,
            world.planning_horizon_days,
            world.episode_days,
            world.severe_shortage_storage_frac,
            ep.config_hash,
        )

    nc_runs = run_all(lambda _ep: NoChangePolicy())
    cstar_runs = run_all(search("exhaustive"))
    c_runs = run_all(search("halving"))

    spreads: list[float] = []
    gaps: list[float] = []
    first_best: list[str] = []
    n = agent.search.forecast_samples
    for _, pol in cstar_runs:
        assert isinstance(pol, SearchPolicy)
        for i, rep in enumerate(pol.reports):
            by_id = {e.plan_id: e.mean for e in rep.evaluations if e.n_samples == n}
            best = min(by_id.values())
            spreads.append(max(by_id.values()) - best)
            baseline_id = next(iter(by_id))  # library order: baseline first
            gaps.append(by_id[baseline_id] - best)
            if i == 0:
                first_best.append(rep.chosen_plan_id)

    def failed(t: Terms) -> bool:
        return t.unmet_essential_ml > ESSENTIAL_TOL_ML or t.severe_shortage_days >= 1

    def score(runs: list[tuple[Terms, Policy]]) -> float:
        return statistics.fmean(objective(t, weights, scale) for t, _ in runs)

    def mean_unmet(runs: list[tuple[Terms, Policy]]) -> float:
        return statistics.fmean(t.unmet_essential_ml for t, _ in runs)

    return FamilyGate(
        family=family,
        no_change_failure_frac=sum(failed(t) for t, _ in nc_runs) / len(seeds),
        cstar_essential_ok_frac=sum(t.unmet_essential_ml <= ESSENTIAL_TOL_ML for t, _ in cstar_runs)
        / len(seeds),
        median_spread=statistics.median(spreads),
        median_baseline_gap=statistics.median(gaps),
        distinct_first_best=len(set(first_best)),
        first_best_plans=tuple(first_best),
        a_score=score(a_runs),
        c_score=score(c_runs),
        cstar_score=score(cstar_runs),
        a_unmet_essential_ml=mean_unmet(a_runs),
        no_change_unmet_essential_ml=mean_unmet(nc_runs),
        cstar_unmet_essential_ml=mean_unmet(cstar_runs),
    )


def print_table(label: str, rows: list[FamilyGate], exp: ExperimentsConfig) -> bool:
    g = exp.gate
    print(f"\n=== decision-relevance gate: {label} (dev seeds, {exp.gate_mismatch_level}) ===")
    print(
        f"{'family':<13} {'no-change fail':>15} {'C* ess-ok':>10} {'spread':>7} "
        f"{'base gap':>8} {'distinct':>8}   {'A':>5} {'C':>5} {'C*':>5}"
    )
    ok_all = True
    for r in rows:
        checks = [
            r.no_change_failure_frac >= g.no_change_failure_frac_min,
            r.cstar_essential_ok_frac >= g.cstar_essential_ok_frac_min,
            r.distinct_first_best >= g.min_distinct_best_plans,
        ]
        ok_all &= all(checks)
        mark = ["PASS" if c else "FAIL" for c in checks]
        print(
            f"{r.family:<13} {r.no_change_failure_frac:>9.0%} {mark[0]} "
            f"{r.cstar_essential_ok_frac:>5.0%} {mark[1]} {r.median_spread:>6.3f} "
            f"{r.median_baseline_gap:>8.3f} {r.distinct_first_best:>3} {mark[2]}   "
            f"{r.a_score:>5.2f} {r.c_score:>5.2f} {r.cstar_score:>5.2f}"
        )
    modal = {Counter(r.first_best_plans).most_common(1)[0][0] for r in rows}
    across = len(modal) > 1
    ok_all &= across
    print(f"modal first-decision C* plan differs across families: {across} ({sorted(modal)})")
    c_beats_a = statistics.fmean(r.c_score for r in rows) < statistics.fmean(
        r.a_score for r in rows
    )
    print(f"C beats A on average (SPEC.md §13, reference): {c_beats_a}")
    print(f"GATE (owner targets): {'PASS' if ok_all else 'FAIL'}")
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
    passed = print_table(args.label, rows, exp)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"gate_{args.label}.json"
    out.write_text(
        json.dumps({"label": args.label, "passed": passed, "families": [asdict(r) for r in rows]})
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
