"""Tune the forecast demand-anomaly decay on development seeds (SPEC.md v0.3 §6.6).

Run: python -m scripts.tune_demand_decay

For every dev seed and family (gate mismatch level), runs Variant A and collects the observed
demand index each day. For each candidate decay d, the 7-day-ahead point forecast made from
the index observed for day t is ``index_t ** (d ** 7)``: the median of the forecast's demand
anomaly (its AR(1) noise has median 1; hazards are excluded because they are unconditional),
and the median is the MAE-optimal point forecast. The error is against the index observed
for day t + 7. Picks the decay with the lowest mean absolute error over the grid
0.70..0.99 (step 0.01). Writes results/demand_decay_tuning.json (git-ignored).
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from pathlib import Path

from agents.baselines import RuleController, public_repair_catalog
from simulation.config import load_agent, load_experiments, load_scenarios, load_world
from simulation.forecast import observed_demand_index
from simulation.runner import make_episode, run_episode

RESULTS = Path(__file__).resolve().parent.parent / "results"
LEAD_DAYS = 7
GRID = tuple(round(0.70 + 0.01 * i, 2) for i in range(30))  # 0.70 .. 0.99


def index_series(indices: Sequence[float | None]) -> list[tuple[float, float]]:
    """(index for day t, index for day t + LEAD_DAYS) pairs where both were observed."""
    return [
        (a, b)
        for a, b in zip(indices, indices[LEAD_DAYS:], strict=False)
        if a is not None and b is not None and a > 0
    ]


def decay_mae(pairs: Sequence[tuple[float, float]], decay: float, lead: int = LEAD_DAYS) -> float:
    """Mean absolute error of the point forecast ``x ** (decay ** lead)`` against ``y``."""
    if not pairs:
        raise ValueError("no forecast/outcome pairs")
    k = decay**lead
    return statistics.fmean(abs(x**k - y) for x, y in pairs)


def main() -> None:
    world, scen, agent, exp = load_world(), load_scenarios(), load_agent(), load_experiments()
    pairs: list[tuple[float, float]] = []
    per_family: dict[str, list[tuple[float, float]]] = {}
    for family in scen.families:
        fam_pairs: list[tuple[float, float]] = []
        for seed in exp.seeds.dev:
            ep = make_episode(world, scen, family, exp.gate_mismatch_level, seed)
            ctrl = RuleController(
                agent.rule_controller,
                public_repair_catalog(world),
                world.budget.initial_usd,
                world.repairs_max_concurrent,
            )
            res = run_episode(ep, ctrl)
            idx = [observed_demand_index(o, ep.forecast_model) for o in res.observations]
            # observation of day t+1 carries the index for day t
            fam_pairs += index_series(idx[1:])
        per_family[family] = fam_pairs
        pairs += fam_pairs

    curve = {d: decay_mae(pairs, d) for d in GRID}
    best = min(curve, key=lambda d: (curve[d], d))
    print(f"7-day-ahead MAE of the demand index, {len(pairs)} pairs, Variant A, dev seeds")
    print(f"{'decay':>6} {'MAE':>8} " + " ".join(f"{f[:12]:>12}" for f in per_family))
    for d in GRID:
        fam = " ".join(f"{decay_mae(p, d):>12.5f}" for p in per_family.values())
        mark = "  <- best" if d == best else ""
        print(f"{d:>6.2f} {curve[d]:>8.5f} {fam}{mark}")
    print(f"persistence baseline (decay 1.0): {decay_mae(pairs, 1.0):.5f}")
    print(f"no-persistence baseline (decay 0): {decay_mae(pairs, 0.0):.5f}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "demand_decay_tuning.json"
    out.write_text(
        json.dumps(
            {
                "lead_days": LEAD_DAYS,
                "policy": "variant_a",
                "mismatch": exp.gate_mismatch_level,
                "seeds": list(exp.seeds.dev),
                "n_pairs": len(pairs),
                "best_decay": best,
                "mae_curve": {f"{d:.2f}": v for d, v in curve.items()},
                "mae_curve_by_family": {
                    f: {f"{d:.2f}": decay_mae(p, d) for d in GRID} for f, p in per_family.items()
                },
            }
        )
    )
    print(f"best decay {best:.2f}; wrote {out}")


if __name__ == "__main__":
    main()
