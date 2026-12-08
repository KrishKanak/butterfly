"""Run experiment episodes (SPEC v0.4 §9): any variants, arms, families, mismatch levels,
seeds and rollout budgets; parallel, resumable, cost-capped.

    python -m experiments.run --run-id pilot-4 --variants B D --arms claude-sonnet-5-5 \\
        --seeds dev:1-2 --cost-cap 3 --estimate-from results/hosted/pilot-3b3/episodes.jsonl
    (the same with --yes to make the API calls)

Arms: ``mock`` (the free heuristic mock: smoke runs) or a hosted model ``model[:off|:adaptive]``.
Without ``--yes`` a run with hosted arms prints the plan - episodes, estimated LLM calls,
cost and runtime from measured episodes (``--estimate-from``) - and stops. Variants without
an LLM (A, A+, C, C*) cost nothing and always run. Held-out test seeds are refused unless
``--allow-test-seeds`` is given (owner approval only).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agents.costs import CostMeter
from agents.llm_clients import (
    CachedClient,
    FaultInjectingMock,
    HeuristicMock,
    LLMClient,
    ResponseCache,
)
from counterfactual.evaluate import Objective
from experiments.grid import (
    LLM_VARIANTS,
    NO_ARM,
    VARIANTS,
    EpisodeKey,
    HeldOutSeedsNotAllowedError,
    Variant,
    check_seeds,
    expand,
    parse_seeds,
)
from experiments.policies import c_min_budget
from experiments.records import code_version
from experiments.runner import EXIT_OK, RunContext, RunStore, run_all
from scripts.hosted_common import REPO, hosted_agent, make_client, run_metadata
from scripts.run_hosted import parse_arm
from simulation.config import AgentConfig, load_agent, load_experiments, load_scenarios, load_world
from telemetry import tracing

MOCK_ARM = "mock"
FAULTS_ARM = "mock-faults"  # the mock with injected invalid replies (CI: fallback display)
MOCK_ARMS = frozenset({MOCK_ARM, FAULTS_ARM})


def mock_client(arm: str) -> LLMClient:
    """The deterministic mock for a mock arm; never calls a model."""
    if arm == FAULTS_ARM:
        return FaultInjectingMock()
    if arm == MOCK_ARM:
        return HeuristicMock()
    raise ValueError(f"{arm!r} is not a mock arm")


def mock_metadata(agent: AgentConfig) -> dict[str, Any]:
    return {
        "model": agent.llm.model,
        "backend": agent.llm.backend,
        "prompt_version": agent.llm.prompt_version,
    }


# --------------------------------------------------------------------------- estimate


def measured(paths: Sequence[Path]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Measured LLM episodes by (arm, variant) from earlier result files."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if e["variant"] in LLM_VARIANTS:
                    out[(e.get("arm", e.get("model")), e["variant"])].append(e)
    return out


def estimate(
    keys: Sequence[EpisodeKey], ref: dict[tuple[str, str], list[dict[str, Any]]], workers: int
) -> float | None:
    """Print episodes, LLM calls, cost and runtime per (arm, variant, budget) from measured
    means; budgets without measurements use the arm's other budgets (flagged). Returns the
    total $ estimate, or None when some arm has no measurement."""
    groups: dict[tuple[str, str, int], int] = defaultdict(int)
    for k in keys:
        if k.variant in LLM_VARIANTS and k.arm not in MOCK_ARMS:
            groups[(k.arm, k.variant, k.rollout_budget)] += 1
    total_cost, total_wall, total_calls, known = 0.0, 0.0, 0.0, True
    print(
        f"{'arm':22} {'var':3} {'budget':>6} {'eps':>4} {'calls':>7} {'$':>8} {'h seq':>6}  basis"
    )
    for (arm, v, b), n in sorted(groups.items()):
        eps = ref.get((arm, v), [])
        same = [e for e in eps if e.get("rollout_budget", 100) == b]
        basis = same or eps
        if not basis:
            known = False
            print(f"{arm:22} {v:3} {b:6d} {n:4d} {'?':>7} {'?':>8} {'?':>6}  no measured episodes")
            continue
        cost = statistics.fmean(e["cost_usd"] for e in basis) * n
        wall = statistics.fmean(e["wall_s"] for e in basis) * n
        calls = statistics.fmean(e["llm_calls"] for e in basis) * n
        total_cost, total_wall, total_calls = (
            total_cost + cost,
            total_wall + wall,
            total_calls + calls,
        )
        note = f"{len(basis)} episodes" + (
            "" if same else " at other budgets (assumes $ independent of budget)"
        )
        print(f"{arm:22} {v:3} {b:6d} {n:4d} {calls:7.0f} {cost:8.2f} {wall / 3600:6.2f}  {note}")
    print(
        f"total: ~{total_calls:.0f} LLM calls, ~${total_cost:.2f}, ~{total_wall / 3600:.2f} h "
        f"sequential, ~{total_wall / 3600 / workers:.2f} h with {workers} workers"
        + ("" if known else " (incomplete: some groups have no measurements)")
    )
    return total_cost if known else None


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--variants", nargs="+", required=True, choices=VARIANTS)
    ap.add_argument("--arms", nargs="+", default=[], help="mock | model[:off|:adaptive]")
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--mismatch", nargs="+", default=None, help="default: the primary level")
    ap.add_argument(
        "--seeds",
        default="dev:0",
        help="dev | test | confirm | dev:1-2 | test:0-29 | confirm:0-29 | 3,5",
    )
    ap.add_argument("--budgets", nargs="+", type=int, default=None, help="rollouts/decision")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--episode-timeout", type=float, default=None, help="seconds per episode")
    ap.add_argument("--cost-cap", type=float, default=None, help="$ for this run ID")
    ap.add_argument("--estimate-from", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=REPO / "results" / "experiments")
    ap.add_argument("--trace", action="store_true", help="spans to <run>/traces.jsonl")
    ap.add_argument("--allow-test-seeds", action="store_true", help="owner-approved runs only")
    ap.add_argument("--yes", action="store_true", help="make the API calls (costs money)")
    args = ap.parse_args(argv)

    world, scen, exp, base = load_world(), load_scenarios(), load_experiments(), load_agent()
    objective = Objective.from_config(world, exp.objective)
    seeds = parse_seeds(args.seeds, exp)
    try:
        check_seeds(seeds, exp, args.allow_test_seeds)
    except (HeldOutSeedsNotAllowedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    variants = cast(list[Variant], args.variants)
    if set(variants) & LLM_VARIANTS and not args.arms:
        print("error: B and D need --arms", file=sys.stderr)
        return 2
    agents: dict[str, AgentConfig] = {NO_ARM: base}
    metadata: dict[str, dict[str, Any]] = {NO_ARM: {}}
    for spec in args.arms:
        if spec in MOCK_ARMS:
            agents[spec], metadata[spec] = base, mock_metadata(base)
        else:
            _, model, thinking = parse_arm(spec)
            agents[spec] = hosted_agent(base, model, thinking)
            metadata[spec] = run_metadata(agents[spec])
    keys = expand(
        variants,
        args.arms,
        args.families or list(scen.families),
        args.mismatch or [exp.grid.primary_mismatch],
        seeds,
        args.budgets or [base.search.rollout_budget],
    )
    c_min = c_min_budget(world, base)
    too_small = sorted(
        {k.rollout_budget for k in keys if k.variant == "C" and k.rollout_budget < c_min}
    )
    if too_small:
        print(
            f"error: C cannot run at budgets {too_small}: successive halving needs at least "
            f"{c_min} rollouts per decision (one per plan of the library)",
            file=sys.stderr,
        )
        return 2
    store = RunStore(args.out / args.run_id)
    done = store.done()
    pending = [k for k in keys if k not in done]
    hosted = [k for k in pending if k.variant in LLM_VARIANTS and k.arm not in MOCK_ARMS]
    workers = args.workers or exp.harness.workers
    timeout = args.episode_timeout or exp.harness.episode_timeout_s
    ledger = store.ledger(args.run_id)
    cap = args.cost_cap if args.cost_cap is not None else base.llm.hosted.cost_cap_usd
    print(
        f"run {args.run_id}: {len(keys)} episodes ({len(done)} done, {len(pending)} pending, "
        f"{len(hosted)} hosted); {workers} workers; episode limit {timeout:.0f} s; "
        f"spent ${ledger['spent_usd']:.4f} of cap ${cap:.2f}; code {code_version()}"
    )
    if hosted:
        estimate(hosted, measured(args.estimate_from), workers)
        if not args.yes:
            print("\nnot run: pass --yes to make the API calls")
            return EXIT_OK
    meter = CostMeter(
        cap, spent_usd=ledger["spent_usd"], unconfirmed_usd=ledger.get("unconfirmed_usd", 0.0)
    )
    meter.by_model.update(ledger["spent_by_model_usd"])
    shared: dict[str, LLMClient] = {}
    if hosted:
        cache = ResponseCache(REPO / base.llm.cache_path)
        any_hosted = next(a for a in agents.values() if a.llm.backend == "hosted")
        shared["hosted"] = CachedClient(make_client(any_hosted, meter), cache)

    def client_for(arm: str) -> LLMClient:
        return mock_client(arm) if arm in MOCK_ARMS else shared["hosted"]

    if args.trace:
        store.dir.mkdir(parents=True, exist_ok=True)
        tracing.configure_jsonl(
            store.dir / "traces.jsonl", resource={"butterfly.run.id": args.run_id}
        )
    ctx = RunContext(args.run_id, world, scen, objective, agents, metadata, client_for, timeout)

    def report(rec: dict[str, Any]) -> None:
        extra = ""
        if rec["variant"] in LLM_VARIANTS:
            extra = (
                f", {rec['llm_calls']} calls, {rec['attempts']} attempts, "
                f"{rec['fallbacks']} fallbacks, ${rec['cost_usd']:.3f}"
                + (" TIMED OUT" if rec["timed_out"] else "")
            )
        label = EpisodeKey.of(rec).label()
        print(f"  {label}: score {rec['raw_score']:.4f}, {rec['wall_s']:.0f}s{extra}")

    try:
        outcome = run_all(pending, ctx, store, workers, meter, on_done=report)
    finally:
        tracing.shutdown()
    if outcome.message:
        print(outcome.message)
    print(
        f"finished {outcome.finished} episodes; run spend ${meter.spent_usd:.4f} "
        f"(unconfirmed ${meter.unconfirmed_usd:.4f})"
    )
    return outcome.code


if __name__ == "__main__":
    raise SystemExit(main())
