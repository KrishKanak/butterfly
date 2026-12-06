"""Replay hosted dev-seed episodes from the LLM response cache: no API calls, $0.

Each episode in ``results/hosted/<run-id>/episodes.jsonl`` is rebuilt with the same agent
config (checked by hash) and run again with an LLM client that serves *only* cached
responses: a cache miss aborts the replay (``CacheMissError``) instead of calling the API.
The replay must reproduce every decision's actions and the episode score exactly; this is
checked. Optional tracing writes the replay's spans to JSONL, and the timing breakdown splits
the original wall time into recorded API latency and local compute measured in the replay.

    python -m scripts.replay_hosted --run-id pilot-3b3 --arm claude-sonnet-5-5 \
        --variant D --family demand_surge --seed 0 --trace results/replay_3c/outlier
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.llm_clients import CachedClient, LLMRequest, LLMResponse, ResponseCache
from agents.planner import LLMPlannerPolicy, make_llm_planner
from counterfactual.evaluate import Objective
from scripts.hosted_common import REPO, hosted_agent, run_metadata
from scripts.run_hosted import parse_arm
from simulation.config import (
    AgentConfig,
    legacy_agent_config_hash,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.forecast import Forecaster
from simulation.runner import EpisodeResult, make_episode, run_episode
from telemetry import tracing


class CacheMissError(Exception):
    """A request was not in the response cache. Deliberately not an ``LLMClientError``: the
    planner must not treat it as a backend error (retry, fallback); the replay stops."""


class CacheOnlyClient:
    """The inner client of a replay: never calls an API."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise CacheMissError(f"not cached: {request.schema_name} prompt {request.prompt_hash()}")


@dataclass
class Replay:
    entry: dict[str, Any]
    policy: LLMPlannerPolicy
    result: EpisodeResult
    score: float
    wall_s: float


def episodes(run_id: str) -> list[dict[str, Any]]:
    path = REPO / "results" / "hosted" / run_id / "episodes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select(
    entries: list[dict[str, Any]],
    arm: str | None,
    variant: str | None,
    family: str | None,
    seed: int | None,
) -> Iterator[dict[str, Any]]:
    for e in entries:
        if (
            (arm is None or e["arm"] == arm)
            and (variant is None or e["variant"] == variant)
            and (family is None or e["family"] == family)
            and (seed is None or e["seed"] == seed)
        ):
            yield e


def same_decision_config(agent: AgentConfig, entry: dict[str, Any]) -> bool:
    """Whether ``agent`` makes the same decisions as the recorded run: its decision hash
    (v0.4); for runs before v0.4, which recorded only the full hash, the full hash this
    config would have had with the transport settings of that time."""
    if "decision_config_hash" in entry:
        return run_metadata(agent)["decision_config_hash"] == entry["decision_config_hash"]
    return legacy_agent_config_hash(agent) == entry["agent_config_hash"]


def replay(
    entry: dict[str, Any], episode_id: str | None = None, cache: ResponseCache | None = None
) -> Replay:
    """Re-run one recorded episode from the cache (default: the configured response cache)
    and check it reproduces exactly."""
    world, scen, exp = load_world(), load_scenarios(), load_experiments()
    _, model, thinking = parse_arm(entry["arm"])
    agent = hosted_agent(load_agent(), model, thinking)
    if not same_decision_config(agent, entry):
        raise SystemExit("agent config differs from the recorded run; replay would not match")
    exp_seeds = set(exp.seeds.dev)
    if entry["seed"] not in exp_seeds:
        raise SystemExit(f"seed {entry['seed']} is not a development seed")
    objective = Objective.from_config(world, exp.objective)
    ep = make_episode(world, scen, entry["family"], entry["mismatch"], entry["seed"])
    if ep.config_hash != entry["config_hash"]:
        raise SystemExit("world/scenario config differs from the recorded run")
    cache = cache if cache is not None else ResponseCache(REPO / agent.llm.cache_path)
    client = CachedClient(CacheOnlyClient(), cache)
    pol = make_llm_planner(
        entry["variant"],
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
    with tracing.episode_scope(episode_id or "replay"):
        res = run_episode(ep, pol)
    wall = time.perf_counter() - started
    score = objective.score(objective.terms(res.records, res.final_state.spend_usd))
    recorded = [d["actions"] for d in entry["decision_records"]]
    if [r.actions for r in pol.records] != recorded:
        raise SystemExit("replayed actions differ from the recorded episode")
    if score != entry["raw_score"]:
        raise SystemExit(f"replayed score {score!r} != recorded {entry['raw_score']!r}")
    return Replay(entry, pol, res, score, wall)


def breakdown(rep: Replay, spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Original wall time = recorded API latency + local compute (measured in the replay)."""
    calls = [c for d in rep.entry["decision_records"] for c in d["llm_calls"]]
    latencies = sorted((c["latency_s"] or 0.0 for c in calls), reverse=True)
    tool_s: dict[str, float] = defaultdict(float)
    for s in spans:
        if s["name"].startswith("execute_tool "):
            tool_s[s["name"].removeprefix("execute_tool ")] += _seconds(s)
    api_s = sum(latencies)
    return {
        "recorded_wall_s": rep.entry["wall_s"],
        "recorded_api_latency_s": api_s,
        "llm_calls": len(calls),
        "slowest_calls_s": latencies[:3],
        "api_latency_without_slowest_s": api_s - latencies[0] if latencies else 0.0,
        "replay_wall_s": rep.wall_s,
        "replay_tool_s_by_name": dict(sorted(tool_s.items(), key=lambda kv: -kv[1])),
        "unaccounted_s": rep.entry["wall_s"] - api_s - rep.wall_s,
    }


def _seconds(span: dict[str, Any]) -> float:
    from datetime import datetime

    def t(iso: str) -> float:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()

    return t(span["end_time"]) - t(span["start_time"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arm")
    ap.add_argument("--variant", choices=["B", "D"])
    ap.add_argument("--family")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--trace", type=Path, help="directory for traces.jsonl and breakdown.json")
    args = ap.parse_args()

    chosen = list(select(episodes(args.run_id), args.arm, args.variant, args.family, args.seed))
    if not chosen:
        raise SystemExit("no recorded episode matches")
    out: list[dict[str, Any]] = []
    for i, entry in enumerate(chosen):
        label = f"{entry['arm']} {entry['variant']} {entry['family']} seed {entry['seed']}"
        trace_path = None
        if args.trace is not None:
            trace_path = args.trace / f"ep-{i}" / "traces.jsonl"
            trace_path.unlink(missing_ok=True)
            tracing.configure_jsonl(trace_path, resource={"butterfly.run.id": "replay-3c"})
        try:
            rep = replay(entry, episode_id=f"ep-{i}")
        finally:
            tracing.shutdown()
        spans = tracing.read_jsonl(trace_path) if trace_path is not None else []
        row = {"episode": label, "trace_episode_id": f"ep-{i}", **breakdown(rep, spans)}
        out.append(row)
        print(
            f"{label}: reproduced ({len(rep.policy.records)} decisions, score {rep.score:.4f}); "
            f"recorded {row['recorded_wall_s']:.1f}s = API {row['recorded_api_latency_s']:.1f}s "
            f"(slowest {row['slowest_calls_s'][0]:.1f}s) + local {row['replay_wall_s']:.1f}s "
            f"+ other {row['unaccounted_s']:.1f}s"
        )
    if args.trace is not None:
        args.trace.mkdir(parents=True, exist_ok=True)
        (args.trace / "breakdown.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
