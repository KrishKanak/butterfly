"""Can the 4-significant-digit prompt rendering (v0.3.2, prompt 3b-3) hide a decision-relevant
difference? Offline, $0: replays cached dev-seed hosted episodes and inspects every tool output
the LLM was shown, at full precision and as rendered (``agents.prompts.compact``).

Rounding to significant digits is monotone, so it can never reverse an order; it can only
make different values look equal. Checks, per decision:

- **tie**: two plans' values in a compare_plans column differ, but render the same;
- **significance**: whether diff_vs_best exceeds 1x or 2x diff_se differs when rendered;
- **affordability**: whether the budget covers a repair or import cost differs when rendered;
- **storage threshold**: whether storage is above a public storage threshold (replan trigger,
  re-arm, severe shortage, terminal reserve) differs when rendered;
- **hazard**: a hazard probability renders as 0, or the two render equal while differing.

Also reports the largest absolute rounding error per field. The gate always checks exactly.

    python -m scripts.check_prompt_rounding --run-id pilot-3b3
"""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Generator, Mapping
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, cast

from pydantic import BaseModel

from agents.tools import ToolRegistry
from scripts.hosted_common import REPO
from scripts.replay_hosted import episodes, replay, select
from simulation.config import load_experiments, load_world

SHOWN = ("observe_world", "get_forecast", "list_actions", "get_history", "compare_plans")
COMPARE_COLUMNS = (
    "mean_shared",
    "mean_all",
    "p90_shared",
    "diff_vs_best",
    "unmet_essential_ml",
    "spend_usd",
)


def rendered(x: float, digits: int) -> float:
    """The value the LLM saw (``compact``'s rounding)."""
    return float(f"{x:.{digits}g}")


@dataclass(frozen=True)
class Finding:
    kind: str
    tool: str
    field: str
    detail: str


def _ge(a: float, b: float) -> bool:
    return a >= b


def check_compare(out: Mapping[str, Any], digits: int) -> list[Finding]:
    found: list[Finding] = []
    rows: list[dict[str, Any]] = out["rows"]
    for col in COMPARE_COLUMNS:
        for a, b in combinations(rows, 2):
            x, y = a[col], b[col]
            if x != y and rendered(x, digits) == rendered(y, digits):
                found.append(
                    Finding(
                        "tie", "compare_plans", col, f"{a['plan_id']} {x!r} vs {b['plan_id']} {y!r}"
                    )
                )
    for r in rows:
        se = r["diff_se"]
        if se is None or se <= 0:
            continue
        d = r["diff_vs_best"]
        for k in (1.0, 2.0):
            full = d > k * se
            shown = rendered(d, digits) > k * rendered(se, digits)
            if full != shown:
                found.append(
                    Finding(
                        "significance",
                        "compare_plans",
                        f"diff_vs_best>{k:g}*diff_se",
                        f"{r['plan_id']} diff {d!r} se {se!r}",
                    )
                )
    return found


def check_actions(out: Mapping[str, Any], digits: int) -> list[Finding]:
    found: list[Finding] = []
    budget = out["budget_usd"]
    costs = [(f"repair {r['id']}", r["cost_usd"]) for r in out["repairs"]]
    costs += [(f"import {o['index']}", o["cost_usd"]) for o in out["import_options"]]
    for name, cost in costs:
        if _ge(budget, cost) != _ge(rendered(budget, digits), rendered(cost, digits)):
            found.append(
                Finding("affordability", "list_actions", name, f"budget {budget!r} cost {cost!r}")
            )
    return found


def check_observation(
    out: Mapping[str, Any], digits: int, thresholds: Mapping[str, float]
) -> list[Finding]:
    found: list[Finding] = []
    storage, cap = out["storage_ml"], out["capacity_ml"]
    for name, frac in thresholds.items():
        level = frac * cap
        if _ge(storage, level) != _ge(rendered(storage, digits), level):
            found.append(
                Finding(
                    "storage_threshold", "observe_world", name, f"storage {storage!r} vs {level!r}"
                )
            )
    return found


def check_forecast(out: Mapping[str, Any], digits: int) -> list[Finding]:
    found: list[Finding] = []
    h = out["hazards"]
    probs = {k: v for k, v in h.items() if isinstance(v, float)}
    for k, v in probs.items():
        if v > 0 and rendered(v, digits) == 0:
            found.append(Finding("hazard", "get_forecast", k, f"{v!r} renders as 0"))
    (ka, a), (kb, b) = sorted(probs.items())
    if a != b and rendered(a, digits) == rendered(b, digits):
        found.append(Finding("hazard", "get_forecast", f"{ka}={kb}", f"{a!r} vs {b!r}"))
    return found


def max_errors(value: Any, digits: int, path: str, out: dict[str, float]) -> None:
    """Largest absolute rounding error per field path (lists collapsed to ``[]``)."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, float):
        out[path] = max(out.get(path, 0.0), abs(value - rendered(value, digits)))
    elif isinstance(value, dict):
        record = cast(dict[str, Any], value)
        for k, v in record.items():
            max_errors(v, digits, f"{path}.{k}" if path else k, out)
    elif isinstance(value, list):
        for v in cast(list[Any], value):
            max_errors(v, digits, f"{path}[]", out)


@contextlib.contextmanager
def capture_shown_outputs() -> Generator[list[tuple[str, dict[str, Any]]], None, None]:
    """Record (tool, full-precision output) for every tool output shown to the LLM.

    Analysis-only: wraps ``ToolRegistry.call`` for the duration and restores it."""
    log: list[tuple[str, dict[str, Any]]] = []
    real = ToolRegistry.call

    def call(self: ToolRegistry, name: str, args: Mapping[str, Any] | None = None) -> BaseModel:
        out = real(self, name, args)
        if name in SHOWN:
            log.append((name, json.loads(out.model_dump_json())))
        return out

    ToolRegistry.call = call  # type: ignore[method-assign]
    try:
        yield log
    finally:
        ToolRegistry.call = real  # type: ignore[method-assign]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    world, exp = load_world(), load_experiments()
    thresholds = {
        "replan_storage_frac": world.replan_storage_frac,
        "replan_storage_rearm_frac": world.replan_storage_rearm_frac,
        "severe_shortage_storage_frac": world.severe_shortage_storage_frac,
        "reserve_frac": exp.objective.reserve_frac,
    }
    findings: list[dict[str, Any]] = []
    errors: dict[str, float] = {}
    n_episodes = n_outputs = 0
    digits = 0
    for entry in select(episodes(args.run_id), None, None, None, None):
        with capture_shown_outputs() as log:
            rep = replay(entry)
        digits = rep.policy._llm.prompt_significant_digits  # pyright: ignore[reportPrivateUsage]
        n_episodes += 1
        day = -1
        for tool, out in log:
            if tool == "observe_world":  # every decision's context starts with it
                day = out["day"]
            n_outputs += 1
            max_errors(out, digits, tool, errors)
            if tool == "compare_plans":
                found = check_compare(out, digits)
            elif tool == "list_actions":
                found = check_actions(out, digits)
            elif tool == "observe_world":
                found = check_observation(out, digits, thresholds)
            elif tool == "get_forecast":
                found = check_forecast(out, digits)
            else:
                found = []
            for f in found:
                findings.append(
                    {
                        "arm": entry["arm"],
                        "variant": entry["variant"],
                        "family": entry["family"],
                        "seed": entry["seed"],
                        "day": day,
                        **asdict(f),
                    }
                )
    by_kind: dict[str, int] = {}
    for f in findings:
        by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
    largest = dict(sorted(errors.items(), key=lambda kv: -kv[1]))
    report: dict[str, Any] = {
        "run_id": args.run_id,
        "significant_digits": digits,
        "episodes": n_episodes,
        "tool_outputs_checked": n_outputs,
        "findings_by_kind": by_kind,
        "findings": findings,
        "max_abs_rounding_error_by_field": largest,
    }
    out_dir = REPO / "results" / "rounding_3c"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.run_id}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{n_episodes} episodes, {n_outputs} tool outputs at {digits} significant digits: "
        f"{len(findings)} findings {by_kind or ''}"
    )
    for f in findings[:20]:
        print(
            f"  {f['arm']} {f['variant']} {f['family']} day {f['day']}: {f['kind']} "
            f"{f['tool']}.{f['field']}: {f['detail']}"
        )
    print("largest rounding errors:")
    for k, v in list(largest.items())[:8]:
        print(f"  {k}: {v:.6g}")


if __name__ == "__main__":
    main()
