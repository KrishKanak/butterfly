"""Phase 3a smoke test: one mock-LLM episode of Variants B and D in each family.

    python scripts/run_llm_smoke.py [--seed 0] [--dump D:drought:7] [--out results/smoke_3a]

Uses the deterministic ``HeuristicMock`` behind the response cache. No real model, no
network. Numbers printed here exercise the plumbing; they are not experimental results.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from agents.llm_clients import CachedClient, HeuristicMock, ResponseCache
from agents.planner import make_llm_planner
from agents.schemas import DecisionRecord
from counterfactual.evaluate import Objective
from simulation.config import load_agent, load_experiments, load_scenarios, load_world
from simulation.forecast import Forecaster
from simulation.runner import make_episode, run_episode
from telemetry import tracing

MISMATCH = "moderate"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/smoke_3a"))
    ap.add_argument("--dump", default=None, help="VARIANT:FAMILY:DAY decision to print in full")
    ap.add_argument(
        "--trace", action="store_true", help="write OpenTelemetry spans to <out>/traces.jsonl"
    )
    args = ap.parse_args()

    world, scen, agent = load_world(), load_scenarios(), load_agent()
    objective = Objective.from_config(world, load_experiments().objective)
    client = CachedClient(HeuristicMock(), ResponseCache(Path(agent.llm.cache_path)))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.trace:
        (args.out / "traces.jsonl").unlink(missing_ok=True)
        tracing.configure_jsonl(args.out / "traces.jsonl", resource={"butterfly.run.id": "smoke"})
    episode_ids: dict[str, str] = {}  # opaque trace episode id -> variant/family (stays local)

    print(
        f"mock smoke | model={agent.llm.model} prompt={agent.llm.prompt_version} "
        f"seed={args.seed} mismatch={MISMATCH}"
    )
    header = (
        f"{'variant':7} {'family':13} {'dec':>3} {'llm':>4} {'retry':>5} {'fallback':>8} "
        f"{'roll/dec':>8} {'roll max':>8} {'raw score':>9} {'secs':>5}"
    )
    print(header)
    fallbacks: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    dumped: DecisionRecord | None = None
    for variant in ("B", "D"):
        for family in scen.families:
            ep = make_episode(world, scen, family, MISMATCH, args.seed)
            pol = make_llm_planner(
                variant,  # type: ignore[arg-type]
                client,
                agent,
                world,
                objective,
                ep.planning_model,
                Forecaster(ep.forecast_model, ep.seed),
                ep.forecast_model,
                ep.config_hash,
            )
            started = time.perf_counter()
            episode_id = f"ep-{len(episode_ids)}"
            episode_ids[episode_id] = f"{variant}/{family}/seed {args.seed}"
            with tracing.episode_scope(episode_id):
                res = run_episode(ep, pol)
            secs = time.perf_counter() - started
            terms = objective.terms(res.records, res.final_state.spend_usd)
            recs = pol.records
            n_fb = sum(r.source == "fallback" for r in recs)
            fallbacks[variant][0] += n_fb
            fallbacks[variant][1] += len(recs)
            rollouts = [r.rollouts_used for r in recs]
            print(
                f"{variant:7} {family:13} {len(recs):3d} "
                f"{sum(len(r.llm_calls) for r in recs):4d} {sum(r.retries for r in recs):5d} "
                f"{n_fb / len(recs):8.0%} {sum(rollouts) / len(recs):8.1f} {max(rollouts):8d} "
                f"{objective.score(terms):9.4f} {secs:5.1f}"
            )
            out = {
                "kind": "phase3a_mock_smoke",
                "variant": variant,
                "family": family,
                "mismatch": MISMATCH,
                "seed": args.seed,
                "model": agent.llm.model,
                "prompt_version": agent.llm.prompt_version,
                "config_hash": ep.config_hash,
                "raw_score": objective.score(terms),
                "fallback_rate": n_fb / len(recs),
                "decisions": [r.model_dump() for r in recs],
            }
            (args.out / f"{variant}_{family}_seed{args.seed}.json").write_text(
                json.dumps(out, indent=1)
            )
            if args.dump:
                v, f, d = args.dump.split(":")
                if (v, f) == (variant, family):
                    dumped = next((r for r in recs if r.day == int(d)), None)

    print(
        "\nfallback rate per variant: "
        + ", ".join(f"{v} {n}/{t} = {n / t:.0%}" for v, (n, t) in fallbacks.items())
    )
    print(f"records written to {args.out}/ (git-ignored)")
    if args.trace:
        tracing.shutdown()
        spans = tracing.read_jsonl(args.out / "traces.jsonl")
        (args.out / "trace_episodes.json").write_text(json.dumps(episode_ids, indent=1))
        n_traces = len({s["context"]["trace_id"] for s in spans})
        print(f"{len(spans)} spans in {n_traces} traces -> {args.out}/traces.jsonl")
    if dumped is not None:
        print("\n" + dumped.model_dump_json(indent=1))


if __name__ == "__main__":
    main()
