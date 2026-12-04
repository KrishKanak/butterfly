"""Deterministic calibration table per scenario family (no noise, no action, nominal values).

Run: python -m scripts.calibration_table

Conditions: "base" uses the family's mean inflow and nominal demand/leakage; "surge" and
"failure" apply the midpoint of the configured ranges. This is a back-of-envelope check of
the configured dynamics, not a simulation; it is input to the Phase 2 tuning gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simulation.config import ScenarioFamily, WorldConfig, load_scenarios, load_world


@dataclass(frozen=True)
class Row:
    family: str
    condition: str
    demand_ml: float
    leakage_frac: float
    required_withdrawal_ml: float
    q_max_ml: float
    inflow_ml: float
    net_change_ml: float
    days_to_empty: float
    binding: str


def _row(
    world: WorldConfig,
    family: str,
    fam: ScenarioFamily,
    condition: str,
    demand_mult: float,
    leak_add: float,
    q_factor: float,
) -> Row:
    demand = demand_mult * sum(
        d.essential_ml_per_day + d.discretionary_ml_per_day for d in world.districts
    )
    lam = min(world.network.leakage_frac + leak_add, world.network.leakage_max_frac)
    required = demand / (1.0 - lam)
    q_max = world.network.q_max_ml_per_day * q_factor
    withdrawal = min(required, q_max)
    inflow = fam.inflow_mean_ml_per_day
    net = inflow - withdrawal
    storage = fam.initial_storage_frac * world.reservoir.capacity_ml
    days = storage / -net if net < 0 else math.inf
    binding = "Q_max" if required > q_max else "storage"
    return Row(family, condition, demand, lam, required, q_max, inflow, net, days, binding)


def build_rows(world: WorldConfig, families: dict[str, ScenarioFamily]) -> list[Row]:
    rows: list[Row] = []
    for name, fam in families.items():
        rows.append(_row(world, name, fam, "base", 1.0, 0.0, 1.0))
        surge_mult = 1.0
        if fam.demand_surge is not None:
            m = fam.demand_surge.multiplier
            surge_mult = 0.5 * (m.low + m.high)
            rows.append(_row(world, name, fam, "surge", surge_mult, 0.0, 1.0))
        if fam.pipe_failure is not None:
            f = fam.pipe_failure
            add = 0.5 * (f.leakage_increase.low + f.leakage_increase.high)
            qf = 0.5 * (f.q_max_factor.low + f.q_max_factor.high)
            rows.append(_row(world, name, fam, "failure", 1.0, add, qf))
            if fam.demand_surge is not None:
                rows.append(_row(world, name, fam, "surge+failure", surge_mult, add, qf))
    return rows


def main() -> None:
    world, scen = load_world(), load_scenarios()
    header = (
        f"{'family':<13} {'condition':<14} {'demand':>7} {'lambda':>6} {'W*':>7} {'Q_max':>6} "
        f"{'inflow':>6} {'net/day':>8} {'days->0':>8}  binding"
    )
    print("units: ML/day except lambda (fraction) and days->0 (days from initial storage)")
    print(header)
    print("-" * len(header))
    for r in build_rows(world, scen.families):
        days = "never" if math.isinf(r.days_to_empty) else f"{r.days_to_empty:.0f}"
        print(
            f"{r.family:<13} {r.condition:<14} {r.demand_ml:7.1f} {r.leakage_frac:6.2f} "
            f"{r.required_withdrawal_ml:7.1f} {r.q_max_ml:6.1f} {r.inflow_ml:6.1f} "
            f"{r.net_change_ml:8.1f} {days:>8}  {r.binding}"
        )


if __name__ == "__main__":
    main()
