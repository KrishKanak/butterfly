"""Hosted (Anthropic API) episodes of Variants B and D: resumable, cost-capped, dev seeds only.

    python -m scripts.run_hosted --run-id pilot --arms claude-haiku-5-5 claude-sonnet-5-5 \
        claude-sonnet-5-5:adaptive claude-opus-5-5 --cost-cap 20 --probe <probe files>
    (the same with --yes to make the calls; --summary to only summarize)

An arm is a model id, optionally with ``:off`` or ``:adaptive`` for its thinking mode (default:
the configured mode; Opus 5.5 always thinks). One run ID may cover several arms; its cost cap
covers all of them together.
Without ``--yes`` it prints a token and cost estimate per model for the pending episodes and
stops. The estimate replays the same episodes with the free mock planner to count calls (by
reply schema) and prompt sizes; real decisions differ, so it is an estimate. With a probe file
each call is priced at the probe's measured mean $ for its schema and model.

Each completed episode is appended to ``results/hosted/<run-id>/episodes.jsonl``; a re-run
with the same run ID skips completed episodes and replays the unfinished one's earlier calls
from the response cache at no cost. ``ledger.json`` keeps the run's total spend: the cost
cap bounds it across resumes. When the next call could cross the cap, the run stops cleanly
(exit code 2) and the unfinished episode is discarded; raise ``--cost-cap`` to continue.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.anthropic_client import HostedBackendFatalError
from agents.costs import CostCapReachedError, CostMeter, price_usd
from agents.llm_clients import (
    CHARS_PER_TOKEN,
    CachedClient,
    HeuristicMock,
    ResponseCache,
    ThinkingMode,
)
from agents.planner import LLMPlannerPolicy, make_llm_planner
from counterfactual.evaluate import Objective
from scripts.hosted_common import REPO, hosted_agent, make_client, percentile, run_metadata
from simulation.config import (
    AgentConfig,
    ExperimentsConfig,
    WorldConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.forecast import Forecaster
from simulation.runner import make_episode, run_episode

DEFAULT_OUTPUT_TOKENS = 200  # tokens per reply for the estimate when no probe file is given
EXIT_COST_CAP = 2
EXIT_FATAL = 3

Key = tuple[str, str, str, str, int]  # arm, variant, family, mismatch, seed


def _planner(
    variant: str, client: Any, agent: AgentConfig, world: WorldConfig, ep: Any, obj: Objective
) -> LLMPlannerPolicy:
    return make_llm_planner(
        variant,  # type: ignore[arg-type]
        client,
        agent,
        world,
        obj,
        ep.planning_model,
        Forecaster(ep.forecast_model, ep.seed),
        ep.forecast_model,
        ep.config_hash,
    )


def _arm_of(episode: dict[str, Any]) -> str:
    return episode.get("arm", episode["model"])


def parse_arm(spec: str) -> tuple[str, str, ThinkingMode | None]:
    """``model`` or ``model:off`` / ``model:adaptive`` -> (label, model, thinking or None)."""
    model, _, mode = spec.partition(":")
    if mode and mode not in ("off", "adaptive"):
        raise SystemExit(f"arm {spec!r}: thinking must be off or adaptive")
    return spec, model, mode if mode else None


def _done(path: Path) -> dict[Key, dict[str, Any]]:
    out: dict[Key, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                out[(_arm_of(e), e["variant"], e["family"], e["mismatch"], e["seed"])] = e
    return out


def _ledger(path: Path, run_id: str, models: list[str]) -> dict[str, Any]:
    ledger: dict[str, Any]
    if path.exists():
        ledger = json.loads(path.read_text())
    else:
        ledger = {
            "run_id": run_id,
            "models": [],
            "spent_usd": 0.0,
            "spent_by_model_usd": {},
            "sessions": [],
        }
    known: list[str] = ledger["models"]
    ledger["models"] = sorted({*known, *models})
    return ledger


def _save_ledger(path: Path, ledger: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=1))
    tmp.replace(path)


def _probe_costs(probes: list[Path], agent: AgentConfig) -> dict[str, float]:
    """Expected $ per call by reply schema, from the first probe arm (in the given files)
    matching this model and thinking mode; empty if none matches.

    Each probe call is repriced with its output capped at the current step limit (a runaway
    now stops there), and the mean is scaled by (1 + the step's invalid share) for the retry
    an invalid reply costs. Cache writes of the conversation are priced as in the probe,
    which over-states the cost now that they are off."""
    hosted = agent.llm.hosted
    model = agent.llm.model
    thinking = hosted.effective_thinking(model)
    prices = hosted.models[model].prices_usd_per_mtok
    for probe in probes:
        data = json.loads(probe.read_text())
        for arm in data["arms"]:
            if arm["model"] != model or arm["thinking"] != thinking:
                continue
            costs: dict[str, list[float]] = {}
            invalid: dict[str, list[bool]] = {}
            for r in arm["calls"]:
                step = r["schema"]
                out = min(r["output_tokens"], hosted.max_tokens(step, thinking))
                w5, w1 = (
                    (0, r["cache_write_tokens"])
                    if hosted.cache_ttl == "1h"
                    else (
                        r["cache_write_tokens"],
                        0,
                    )
                )
                cost = price_usd(prices, r["input_tokens"], w5, w1, r["cache_read_tokens"], out)
                costs.setdefault(step, []).append(cost)
                invalid.setdefault(step, []).append(not r["valid"])
            return {
                step: sum(v) / len(v) * (1 + sum(invalid[step]) / len(invalid[step]))
                for step, v in costs.items()
            }
    return {}  # no matching arm: fall back to the token-count estimate


def estimate(
    label: str,
    pending: list[Key],
    agent: AgentConfig,
    world: WorldConfig,
    obj: Objective,
    per_call: dict[str, float],
) -> float:
    """Expected $ for the pending episodes. A mock replay of each episode gives the calls (by
    reply schema) and prompt sizes; each call is priced at the probe's measured mean cost for
    its schema when available, else from characters/4 tokens with no caching."""
    scen = load_scenarios()
    prices = agent.llm.hosted.models[agent.llm.model].prices_usd_per_mtok
    total = 0.0
    how = "probe-measured $/call by schema" if per_call else "chars/4 tokens, no caching"
    print(f"{label} estimate (mock replay of calls; {how}):")
    for _, variant, family, mismatch, seed in pending:
        mock = HeuristicMock()
        ep = make_episode(world, scen, family, mismatch, seed)
        pol = _planner(variant, mock, agent, world, ep, obj)
        run_episode(ep, pol)
        chars = sum(sum(len(m.content) for m in r.messages) for r in mock.requests)
        calls = len(mock.requests)
        cost = 0.0
        for r in mock.requests:
            if r.schema_name in per_call:
                cost += per_call[r.schema_name]
            else:
                tokens = sum(len(m.content) for m in r.messages) / CHARS_PER_TOKEN
                cost += (tokens * prices.input + DEFAULT_OUTPUT_TOKENS * prices.output) / 1e6
        total += cost
        print(
            f"  {variant} {family:13} seed {seed}: {calls:3d} calls, "
            f"~{chars / CHARS_PER_TOKEN / max(calls, 1):6.0f} prompt tokens/call, ~${cost:.3f}"
        )
    print(f"  {label} subtotal ~${total:.2f} for {len(pending)} episodes")
    return total


def episode_record(
    pol: LLMPlannerPolicy, key: Key, meta: dict[str, Any], score: float, wall_s: float
) -> dict[str, Any]:
    _, variant, family, mismatch, seed = key
    recs = pol.records
    calls = [c for r in recs for c in r.llm_calls]
    lat = [c.latency_s for c in calls if c.latency_s is not None]
    steps = sorted({c.schema_name for c in calls})
    return {
        **meta,
        "variant": variant,
        "family": family,
        "mismatch": mismatch,
        "seed": seed,
        "raw_score": score,
        "wall_s": wall_s,
        "decisions": len(recs),
        "fallbacks": sum(r.source == "fallback" for r in recs),
        "retries": sum(r.retries for r in recs),
        "llm_calls": len(calls),
        "cached_calls": sum(c.cached for c in calls),
        "invalid_calls": sum(not c.valid for c in calls),
        "runaway_calls": sum(c.runaway for c in calls),
        "runaway_by_step": {s: sum(c.runaway for c in calls if c.schema_name == s) for s in steps},
        "calls_by_step": {s: sum(c.schema_name == s for c in calls) for s in steps},
        "input_tokens": sum(c.input_tokens for c in calls),
        "cache_write_tokens": sum(c.cache_write_tokens for c in calls),
        "cache_read_tokens": sum(c.cache_read_tokens for c in calls),
        "output_tokens": sum(c.completion_tokens for c in calls),
        "thinking_tokens": sum(c.thinking_tokens for c in calls),
        "cost_usd": sum(c.cost_usd for c in calls),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "served_models": sorted({c.served_model for c in calls if c.served_model}),
        "decision_records": [r.model_dump() for r in recs],
    }


def summary(episodes: list[dict[str, Any]], exp: ExperimentsConfig, families: int) -> None:
    """Per model and variant: rates, latency, tokens, cost and runtime per episode, and the
    cost/runtime projections for the primary analysis, the full grid and the secondary arm."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for e in episodes:
        by_arm.setdefault(_arm_of(e), []).append(e)
    if not by_arm:
        print("no completed episodes")
        return
    for arm, eps in by_arm.items():
        print(f"\n{arm} (thinking {eps[0]['thinking']})")
        _model_summary(eps, exp, families)
    print("\nruns away (calls cut off or over the rationale limit) / calls, by arm and step:")
    for arm, eps in by_arm.items():
        steps: dict[str, list[int]] = {}
        for e in eps:
            for step, n in e["calls_by_step"].items():
                tally = steps.setdefault(step, [0, 0])
                tally[0] += e["runaway_by_step"].get(step, 0)
                tally[1] += n
        cells = ", ".join(f"{st} {r}/{n}" for st, (r, n) in sorted(steps.items()))
        print(f"  {arm:28} {cells}")
    print("\ndev seed 0 raw scores (lower is better; PLUMBING CHECK ONLY, not results):")
    fams = sorted({e["family"] for e in episodes})
    print(f"  {'arm':28} {'var':3} " + " ".join(f"{f:>13}" for f in fams))
    for arm, eps in by_arm.items():
        for v in sorted({e["variant"] for e in eps}):
            row = {e["family"]: e["raw_score"] for e in eps if e["variant"] == v}
            cells = " ".join(f"{row[f]:13.4f}" if f in row else f"{'-':>13}" for f in fams)
            print(f"  {arm:28} {v:3} {cells}")


def _model_summary(episodes: list[dict[str, Any]], exp: ExperimentsConfig, families: int) -> None:
    by_v: dict[str, list[dict[str, Any]]] = {}
    for e in episodes:
        by_v.setdefault(e["variant"], []).append(e)
    print(
        f"{'variant':7} {'eps':>3} {'dec':>4} {'calls':>5} {'invalid':>7} {'runaway':>7} "
        f"{'retry':>6} "
        f"{'fallback':>8} {'p50 s':>6} {'p95 s':>6} {'tok/ep':>8} {'think/ep':>8} "
        f"{'$/ep':>7} {'min/ep':>6}"
    )
    per_ep: dict[str, tuple[float, float]] = {}
    for v, eps in sorted(by_v.items()):
        dec = sum(e["decisions"] for e in eps)
        calls = sum(e["llm_calls"] for e in eps)
        lat = [
            c["latency_s"]
            for e in eps
            for d in e["decision_records"]
            for c in d["llm_calls"]
            if c["latency_s"] is not None
        ]
        tokens = sum(
            e["input_tokens"]
            + e["cache_write_tokens"]
            + e["cache_read_tokens"]
            + e["output_tokens"]
            for e in eps
        )
        think = sum(e["thinking_tokens"] for e in eps) / len(eps)
        cost = sum(e["cost_usd"] for e in eps) / len(eps)
        wall = sum(e["wall_s"] for e in eps) / len(eps)
        per_ep[v] = (cost, wall)
        p50, p95 = percentile(lat, 50), percentile(lat, 95)
        print(
            f"{v:7} {len(eps):3d} {dec:4d} {calls:5d} "
            f"{sum(e['invalid_calls'] for e in eps) / max(calls, 1):7.1%} "
            f"{sum(e['runaway_calls'] for e in eps):7d} "
            f"{sum(e['retries'] for e in eps) / max(dec, 1):6.1%} "
            f"{sum(e['fallbacks'] for e in eps) / max(dec, 1):8.1%} "
            f"{p50 or 0:6.2f} {p95 or 0:6.2f} {tokens / len(eps):8.0f} {think:8.0f} "
            f"{cost:7.3f} {wall / 60:6.1f}"
        )
    seeds = exp.seeds.test_per_family
    levels = len(exp.grid.mismatch_levels)
    print("projections from these per-episode means (sequential runtime):")
    if "D" in per_ep:
        n = families * seeds
        c, w = per_ep["D"]
        print(f"  primary analysis (D, {n} episodes): ~${c * n:.0f}, ~{w * n / 3600:.1f} h")
    if {"B", "D"} <= set(per_ep):
        n = families * seeds * levels
        c = (per_ep["B"][0] + per_ep["D"][0]) * n
        w = (per_ep["B"][1] + per_ep["D"][1]) * n
        print(f"  full grid (B+D, {2 * n} episodes): ~${c:.0f}, ~{w / 3600:.1f} h")
        n2 = families * exp.grid.secondary_seeds_per_family
        c2 = (per_ep["B"][0] + per_ep["D"][0]) * n2
        w2 = (per_ep["B"][1] + per_ep["D"][1]) * n2
        print(f"  secondary-arm size (B+D, {2 * n2} episodes): ~${c2:.0f}, ~{w2 / 3600:.1f} h")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument(
        "--arms", "--models", "--model", nargs="+", default=None, help="model[:off|:adaptive]"
    )
    ap.add_argument("--variants", nargs="+", default=["B", "D"], choices=["B", "D"])
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--mismatch", default=None, help="default: the grid's primary level")
    ap.add_argument("--cost-cap", type=float, default=None, help="$ for this run ID (all models)")
    ap.add_argument("--probe", type=Path, nargs="+", default=[], help="probe files ($/call)")
    ap.add_argument("--out", type=Path, default=Path("results/hosted"))
    ap.add_argument("--yes", action="store_true", help="make the API calls (costs money)")
    ap.add_argument("--summary", action="store_true", help="only summarize completed episodes")
    args = ap.parse_args()

    world, scen, exp = load_world(), load_scenarios(), load_experiments()
    base = load_agent()
    obj = Objective.from_config(world, exp.objective)
    families = args.families or list(scen.families)
    mismatch = args.mismatch or exp.grid.primary_mismatch
    if not set(args.seeds) <= set(exp.seeds.dev):
        raise SystemExit("hosted runs before Phase 4 use development seeds only")
    run_dir = args.out / args.run_id
    episodes_path, ledger_path = run_dir / "episodes.jsonl", run_dir / "ledger.json"
    done = _done(episodes_path)

    if args.summary:
        summary(list(done.values()), exp, len(scen.families))
        return
    if not args.arms:
        raise SystemExit("--arms is required (except with --summary)")
    arms = [parse_arm(a) for a in args.arms]
    agents = {label: hosted_agent(base, model, thinking) for label, model, thinking in arms}
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = _ledger(ledger_path, args.run_id, [model for _, model, _ in arms])

    keys: list[Key] = [
        (m, v, f, mismatch, s)
        for m in agents
        for v in args.variants
        for f in families
        for s in args.seeds
    ]
    pending = [k for k in keys if k not in done]
    cap = args.cost_cap if args.cost_cap is not None else base.llm.hosted.cost_cap_usd
    print(
        f"run {args.run_id}: arms {', '.join(agents)}; {len(keys)} episodes "
        f"({len(done)} done, {len(pending)} pending); spent so far ${ledger['spent_usd']:.4f}; "
        f"cap ${cap:.2f} for the whole run"
    )
    if not pending:
        summary(list(done.values()), exp, len(scen.families))
        return
    totals: dict[str, float] = {}
    for m, agent in agents.items():
        mine = [k for k in pending if k[0] == m]
        if mine:
            totals[m] = estimate(m, mine, agent, world, obj, _probe_costs(args.probe, agent))
    print("estimate per arm: " + ", ".join(f"{m} ~${c:.2f}" for m, c in totals.items()))
    total = sum(totals.values())
    remaining = max(0.0, cap - ledger["spent_usd"])
    print(f"estimate total ~${total:.2f}; cap ${cap:.2f} (remaining ${remaining:.2f})")
    if not args.yes:
        print("\nnot run: pass --yes to make the calls")
        return

    meter = CostMeter(cap, spent_usd=ledger["spent_usd"])
    meter.by_model.update(ledger["spent_by_model_usd"])
    client = CachedClient(
        make_client(next(iter(agents.values())), meter), ResponseCache(REPO / base.llm.cache_path)
    )
    session = {"started_utc": datetime.now(UTC).isoformat(), "cap_usd": cap}
    ledger["sessions"].append(session)
    code = 0

    def save() -> None:
        ledger["spent_usd"] = meter.spent_usd
        ledger["spent_by_model_usd"] = dict(meter.by_model)
        _save_ledger(ledger_path, ledger)

    try:
        for key in pending:
            arm, variant, family, mm, seed = key
            agent = agents[arm]
            meta = {"run_id": args.run_id, "arm": arm, **run_metadata(agent)}
            ep = make_episode(world, scen, family, mm, seed)
            pol = _planner(variant, client, agent, world, ep, obj)
            started = time.perf_counter()
            res = run_episode(ep, pol)
            wall = time.perf_counter() - started
            score = obj.score(obj.terms(res.records, res.final_state.spend_usd))
            rec = episode_record(pol, key, {**meta, "config_hash": ep.config_hash}, score, wall)
            with episodes_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            done[key] = rec
            save()
            print(
                f"  {arm} {variant} {family:13} seed {seed}: {rec['decisions']} decisions, "
                f"{rec['llm_calls']} calls, {rec['fallbacks']} fallbacks, "
                f"${rec['cost_usd']:.3f}, {wall:.0f}s (run total ${meter.spent_usd:.3f})"
            )
    except CostCapReachedError as exc:
        print(f"\nstopped cleanly: {exc}")
        code = EXIT_COST_CAP
    except HostedBackendFatalError as exc:
        print(f"\nstopped: {exc}")
        code = EXIT_FATAL
    finally:
        session["ended_utc"] = datetime.now(UTC).isoformat()
        session["spent_usd_after"] = meter.spent_usd
        save()
    summary(list(done.values()), exp, len(scen.families))
    sys.exit(code)


if __name__ == "__main__":
    main()
