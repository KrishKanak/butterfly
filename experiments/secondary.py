"""Secondary comparisons on the main grid (SPEC v0.4 §9.4, §9.6): descriptive only.

These are NOT the pre-registered primary comparison (D vs C, ``experiments.analysis``) and not
the confirmatory tests (``experiments.confirm``). No multiplicity correction is applied, and
none of these intervals should be read as a test. They use the primary analysis's method so the
numbers are comparable: paired by (family, seed), scores normalized by Variant A's dev-seed mean
per family, family-stratified percentile bootstrap from the configured seed.

Comparisons (diff = first - second; negative = first better):

- secondary question 1, simulation helps the LLM: primary-model D vs primary-model B;
- primary-model B vs C (where the LLM without simulation stands against search);
- secondary question 2, the secondary model (its B and D on its own test seeds): its D vs its
  B, vs the primary model's B, vs C, and vs the primary model's D.

The seeds of each comparison are those of its first variant; the second must have every one of
them (an incomplete pair is an error).

    python -m experiments.secondary results/experiments/grid-v04/episodes.jsonl \\
        --name secondary-v04
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.analysis import (
    IncompletePairingError,
    Pair,
    a_reference,
    code_versions,
    compare,
    llm_rates,
    load,
    select,
)
from experiments.grid import EPISODES_FILE, NO_ARM, held_out_seeds
from simulation.config import ExperimentsConfig, load_agent, load_experiments, load_scenarios

LABEL = (
    "SECONDARY (descriptive): not the pre-registered primary comparison or a confirmatory "
    "test; no multiplicity correction"
)


@dataclass(frozen=True)
class Side:
    variant: str
    arm: str  # "primary", "secondary" (the configured model labels) or NO_ARM

    def resolve(self, exp: ExperimentsConfig) -> str:
        return {"primary": exp.grid.primary_model, "secondary": exp.grid.secondary_model}.get(
            self.arm, self.arm
        )


@dataclass(frozen=True)
class Spec:
    id: str
    question: str
    x: Side
    y: Side


SPECS: tuple[Spec, ...] = (
    Spec("primary_D-primary_B", "Q1: does simulation help the LLM?", Side("D", "primary"),
         Side("B", "primary")),
    Spec("primary_B-C", "the LLM without simulation vs search", Side("B", "primary"),
         Side("C", NO_ARM)),
    Spec("secondary_D-secondary_B", "Q2: does simulation help a smaller model?",
         Side("D", "secondary"), Side("B", "secondary")),
    Spec("secondary_D-primary_B", "Q2: smaller model with simulation vs larger without",
         Side("D", "secondary"), Side("B", "primary")),
    Spec("secondary_D-C", "Q2: smaller model with simulation vs search",
         Side("D", "secondary"), Side("C", NO_ARM)),
    Spec("secondary_D-primary_D", "Q2: smaller vs larger model, both with simulation",
         Side("D", "secondary"), Side("D", "primary")),
)  # fmt: skip


def _pick(
    episodes: list[dict[str, Any]],
    side: Side,
    exp: ExperimentsConfig,
    mismatch: str,
    budget: int,
    seeds: set[int],
) -> dict[Pair, dict[str, Any]]:
    # A+ and the LLM-free variants have no rollout budget of their own to filter on except C.
    b = budget if side.variant in ("C", "D") else None
    return select(episodes, side.variant, side.resolve(exp), mismatch, b, seeds)


def _sum(eps: dict[Pair, dict[str, Any]], field: str) -> int | None:
    """Total of an LLM-only field (None when the variant has no LLM)."""
    values = [e.get(field) for e in eps.values()]
    return None if any(v is None for v in values) else sum(int(v) for v in values if v is not None)


def secondary(
    episodes: list[dict[str, Any]],
    exp: ExperimentsConfig,
    families: Sequence[str],
    mismatch: str,
    budget: int,
    ref: dict[str, float] | None = None,
) -> dict[str, Any]:
    cfg = exp.analysis
    test = set(held_out_seeds(exp))
    ref = ref or a_reference(families, mismatch, exp)
    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for spec in SPECS:
        x = _pick(episodes, spec.x, exp, mismatch, budget, test)
        if not x:
            raise ValueError(f"{spec.id}: no {spec.x.variant} episodes on test seeds")
        y_all = _pick(episodes, spec.y, exp, mismatch, budget, test)
        missing = sorted(p for p in x if p not in y_all)
        if missing:
            raise IncompletePairingError(f"{spec.id}: no {spec.y.variant} for {missing}")
        y = {p: y_all[p] for p in x}
        for p in x:
            if x[p]["config_hash"] != y[p]["config_hash"]:
                raise ValueError(f"{spec.id}: pair {p} was played on different world configs")
        used |= {p[1] for p in x}
        per_family: dict[str, Any] = {}
        for i, f in enumerate(families):
            fx = {p: e for p, e in x.items() if p[0] == f}
            if not fx:
                continue
            fy = {p: y[p] for p in fx}
            per_family[f] = {
                **compare(fx, fy, ref, cfg, [cfg.bootstrap_seed, i]).as_dict(),
                "normalized_mean": {
                    "x": statistics.fmean(e["raw_score"] for e in fx.values()) / ref[f],
                    "y": statistics.fmean(e["raw_score"] for e in fy.values()) / ref[f],
                },
                "seeds": sorted(p[1] for p in fx),
            }
        out.append(
            {
                "id": spec.id,
                "question": spec.question,
                "x": {"variant": spec.x.variant, "arm": spec.x.resolve(exp)},
                "y": {"variant": spec.y.variant, "arm": spec.y.resolve(exp)},
                "x_fallback_decisions": _sum(x, "fallbacks"),
                "x_decisions": _sum(x, "decisions"),
                # None for a variant without an LLM (it has no fallbacks to report).
                "y_fallback_decisions": _sum(y, "fallbacks"),
                "y_decisions": None if _sum(y, "fallbacks") is None else _sum(y, "decisions"),
                "overall": compare(x, y, ref, cfg, cfg.bootstrap_seed).as_dict(),
                "per_family": per_family,
            }
        )
    return {
        "analysis": "secondary comparisons, paired by (family, seed), A-normalized",
        "label": LABEL,
        "seed_set": "test",
        "mismatch": mismatch,
        "rollout_budget": budget,
        "config": cfg.model_dump(),
        "input_code_versions": code_versions(episodes),
        "a_reference": {"seeds": list(exp.seeds.dev), "mean_raw_by_family": ref},
        "comparisons": out,
        "llm_rates": llm_rates(episodes, used, mismatch),
    }


def markdown(result: dict[str, Any]) -> str:
    lines = [
        f"## Secondary comparisons ({result['mismatch']} mismatch, test seeds)",
        "",
        f"**{result['label']}.** diff = first - second, A-normalized; negative = first better.",
        "",
        "| comparison | pairs | mean diff | 95% CI | W / T / L | first's fallback decisions |",
        "|---|---|---|---|---|---|",
    ]
    for c in result["comparisons"]:
        o = c["overall"]
        name = f"{c['x']['variant']} ({c['x']['arm']}) - {c['y']['variant']} ({c['y']['arm']})"
        lines.append(
            f"| {name} | {o['n']} | {o['mean_diff']:+.4f} | "
            f"[{o['ci_low']:+.4f}, {o['ci_high']:+.4f}] | "
            f"{o['wins']} / {o['ties']} / {o['losses']} | "
            f"{c['x_fallback_decisions']} of {c['x_decisions']} |"
        )
    lines += ["", "Code versions in the input files (every line):", ""]
    lines += [
        f"- `{v['git_commit']}`: {v['lines']} lines, {v['dirty_lines']} from a dirty tree"
        for v in result["input_code_versions"]
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("episodes", type=Path, nargs="+", help="episodes.jsonl files")
    ap.add_argument("--name", required=True, help="output: results/analysis/<name>.json")
    args = ap.parse_args(argv)
    wrong = [str(p) for p in args.episodes if p.name != EPISODES_FILE]
    if wrong:
        print(f"error: only {EPISODES_FILE} files can be analysed; got {wrong}", file=sys.stderr)
        return 2
    exp, scen, agent = load_experiments(), load_scenarios(), load_agent()
    result = secondary(
        load(args.episodes),
        exp,
        list(scen.families),
        exp.grid.primary_mismatch,
        agent.search.rollout_budget,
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
