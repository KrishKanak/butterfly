"""Run Variant A on one seed of each scenario family and print weekly trajectories.

Run: python -m scripts.run_variant_a [--seed 0] [--mismatch moderate]

Writes the full daily series to results/phase1_variant_a.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from agents.baselines import RuleController, public_repair_catalog
from simulation.actions import SetRestriction, StartRepair
from simulation.config import config_hash, load_agent, load_scenarios, load_world
from simulation.runner import DecisionLog, make_episode, run_episode

RESULTS = Path(__file__).resolve().parent.parent / "results"


def describe(log: DecisionLog) -> str:
    parts: list[str] = []
    for a in log.actions:
        match a:
            case SetRestriction(level=level):
                parts.append(f"restriction L{level}")
            case StartRepair(project_id=pid):
                parts.append(f"repair {pid}")
            case _:
                parts.append(a.kind)
    return f"d{log.day} {log.reason}: {', '.join(parts)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mismatch", default="moderate")
    args = ap.parse_args()
    world, scen, agent = load_world(), load_scenarios(), load_agent()
    out: dict[str, object] = {
        "seed": args.seed,
        "mismatch": args.mismatch,
        "config_hash": config_hash(world, scen, agent),
        "families": {},
    }
    families_out: dict[str, object] = {}
    cap = world.reservoir.capacity_ml
    for family, fam in scen.families.items():
        ep = make_episode(world, scen, family, args.mismatch, args.seed)
        ctrl = RuleController(
            agent.rule_controller,
            public_repair_catalog(world, fam),
            world.budget.initial_usd,
            world.repairs_max_concurrent,
        )
        res = run_episode(ep, ctrl)
        recs = res.records
        cum_unmet_e: list[float] = []
        acc = 0.0
        for r in recs:
            acc += r.unmet_essential_ml
            cum_unmet_e.append(acc)
        spend_end = [r.spend_usd for r in recs]  # spend at start of day (after actions)
        severe = sum(
            1
            for r in recs
            if r.storage_end_ml < world.severe_shortage_storage_frac * cap
            or r.unmet_essential_ml > 1e-9
        )
        mean_sat = math.fsum(r.satisfaction for r in recs) / len(recs)
        unmet_d = math.fsum(r.unmet_discretionary_ml for r in recs)
        print(f"\n=== {family}  (seed {args.seed}, mismatch {args.mismatch}) ===")
        exo = ep.exogenous
        if exo.surge:
            s = exo.surge
            print(
                f"surge: days {s.start_day}-{s.start_day + s.duration_days - 1} x{s.multiplier:.2f}"
            )
        if exo.failure:
            f = exo.failure
            print(
                f"pipe failure: day {f.day}, leakage +{f.leakage_increase:.3f}, "
                f"Q_max x{f.q_max_factor:.2f}"
            )
        print(
            f"{'day':>4} {'storage ML':>11} {'% cap':>6} {'restr':>5} "
            f"{'cum unmet ess ML':>17} {'cum spend $':>13}"
        )
        for d in [*range(0, 90, 7), 89]:
            r = recs[d]
            print(
                f"{d + 1:>4} {r.storage_end_ml:>11.0f} {100 * r.storage_end_ml / cap:>5.1f}% "
                f"{r.restriction:>5} {cum_unmet_e[d]:>17.1f} {spend_end[d]:>13,.0f}"
            )
        print(
            f"totals: unmet essential {cum_unmet_e[-1]:.1f} ML, "
            f"unmet discretionary {unmet_d:.1f} ML, "
            f"spend ${res.final_state.spend_usd:,.0f}, severe-shortage days {severe}, "
            f"mean satisfaction {mean_sat:.3f}"
        )
        print("decisions:", "; ".join(describe(x) for x in res.decisions if x.actions))
        families_out[family] = {
            "storage_ml": [r.storage_end_ml for r in recs],
            "cum_unmet_essential_ml": cum_unmet_e,
            "spend_usd": spend_end,
            "restriction": [r.restriction for r in recs],
            "unmet_discretionary_ml_total": unmet_d,
            "severe_shortage_days": severe,
            "mean_satisfaction": mean_sat,
        }
    out["families"] = families_out
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "phase1_variant_a.json"
    path.write_text(json.dumps(out))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
