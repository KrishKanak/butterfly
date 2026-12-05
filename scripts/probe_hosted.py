"""Phase 3b probe: 10 fixed planner prompts per model arm, sent to the Anthropic API.

    python -m scripts.probe_hosted            # prints the prompts' cost estimate and stops
    python -m scripts.probe_hosted --yes      # runs the probe

Prompts are captured from a deterministic mock run (dev seed 0, moderate mismatch), so every
arm sees the same 10 requests in the same order. They include three consecutive calls of one
D decision and the next decision's calls, so in-decision and cross-decision cache reuse are
both measured. Later turns contain the mock's earlier replies.

Arms: Sonnet 5.5 and Haiku 5.5 with thinking off; Sonnet 5.5 with adaptive thinking;
Opus 5.5 (always adaptive thinking: it cannot be turned off). ``--arms`` picks a subset.
Reports per arm: schema-valid output rate, latency p50/p95, real tokens, cache hit rate
(cache reads / prompt tokens) and cost per call. Responses bypass the response cache, so
every call is billed and timed. Thinking content is never read or written.
Dev seeds only; never a test seed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from agents.anthropic_client import HostedBackendFatalError
from agents.costs import CostMeter, worst_case_usd
from agents.llm_clients import (
    CHARS_PER_TOKEN,
    HeuristicMock,
    LLMClientError,
    LLMRequest,
    LLMResponse,
    ThinkingMode,
)
from agents.planner import make_llm_planner
from agents.schemas import BCommit, DChoice, DFinalCommit, ProposePlans
from counterfactual.evaluate import Objective
from scripts.hosted_common import (
    hosted_agent,
    make_client,
    out_path,
    percentile,
    run_metadata,
)
from simulation.config import (
    AgentConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.forecast import Forecaster
from simulation.runner import make_episode, run_episode

SEED = 0
MISMATCH = "moderate"
OUTPUTS: dict[str, type[BaseModel]] = {
    m.__name__: m for m in (ProposePlans, DChoice, DFinalCommit, BCommit)
}
# (variant, family, decision index, call index): 10 prompts, in send order.
PICKS: tuple[tuple[str, str, int, int], ...] = (
    ("D", "drought", 0, 0),
    ("D", "drought", 0, 1),
    ("D", "drought", 0, 2),
    ("D", "drought", 1, 0),
    ("D", "drought", 1, 1),
    ("D", "pipe_failure", 0, 0),
    ("D", "combined", 0, 0),
    ("B", "drought", 0, 0),
    ("B", "drought", 1, 0),
    ("B", "pipe_failure", 0, 0),
)
ARMS: tuple[tuple[str, str, ThinkingMode], ...] = (
    ("sonnet-off", "claude-sonnet-5-5", "off"),
    ("haiku-off", "claude-haiku-5-5", "off"),
    ("sonnet-adaptive", "claude-sonnet-5-5", "adaptive"),
    ("opus-adaptive", "claude-opus-5-5", "adaptive"),  # Opus 5.5 cannot turn thinking off
)
ASSUMED_OUTPUT_TOKENS = 200  # tokens per reply, for the pre-run estimate only (thinking off)
ASSUMED_THINKING_TOKENS = 1500  # tokens per reply with adaptive thinking, estimate only


@dataclass
class Recorder:
    """Wraps the mock; remembers each decision's requests in order."""

    inner: HeuristicMock
    calls: list[LLMRequest] = field(default_factory=lambda: [])

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        return self.inner.complete(request)


def capture(agent: AgentConfig) -> list[tuple[str, LLMRequest]]:
    """The PICKS requests, from mock episodes (the hosted agent config sets the prompt)."""
    world, scen = load_world(), load_scenarios()
    objective = Objective.from_config(world, load_experiments().objective)
    wanted = {(v, f) for v, f, _, _ in PICKS}
    per_decision: dict[tuple[str, str], list[list[LLMRequest]]] = {}
    for variant, family in sorted(wanted):
        rec = Recorder(HeuristicMock())
        ep = make_episode(world, scen, family, MISMATCH, SEED)
        pol = make_llm_planner(
            variant,  # type: ignore[arg-type]
            rec,
            agent,
            world,
            objective,
            ep.planning_model,
            Forecaster(ep.forecast_model, ep.seed),
            ep.forecast_model,
            ep.config_hash,
        )
        run_episode(ep, pol)
        # Decisions consume the recorded requests in order, one per logged LLM call.
        groups: list[list[LLMRequest]] = []
        start = 0
        for record in pol.records:
            groups.append(rec.calls[start : start + len(record.llm_calls)])
            start += len(record.llm_calls)
        per_decision[(variant, family)] = groups
    out: list[tuple[str, LLMRequest]] = []
    for variant, family, d, c in PICKS:
        out.append((f"{variant}:{family}:d{d}:c{c}", per_decision[(variant, family)][d][c]))
    return out


def _arm_request(req: LLMRequest, agent: AgentConfig, thinking: ThinkingMode) -> LLMRequest:
    llm = agent.llm
    max_tokens = llm.hosted.max_tokens(req.schema_name, thinking)
    return replace(
        req,
        model=llm.model,
        effort=llm.hosted.effort,
        thinking=thinking,
        max_tokens=max_tokens,
    )


def estimate(prompts: list[tuple[str, LLMRequest]], agents: dict[str, AgentConfig]) -> None:
    """Print an expected and a worst-case cost per arm before any call is made."""
    print("cost estimate before running (no API calls made):")
    total_exp = total_worst = 0.0
    for name, model, thinking in ARMS:
        if name not in agents:
            continue
        agent = agents[name]
        cfg = agent.llm.hosted.models[model]
        p = cfg.prices_usd_per_mtok
        exp = worst = 0.0
        for _, req in prompts:
            r = _arm_request(req, agent, thinking)
            chars = sum(len(m.content) for m in r.messages) + len(r.output_schema)
            out = ASSUMED_OUTPUT_TOKENS + (ASSUMED_THINKING_TOKENS if thinking == "adaptive" else 0)
            exp += (chars / CHARS_PER_TOKEN * p.input + out * p.output) / 1e6
            worst += worst_case_usd(
                cfg, chars, r.max_tokens, agent.llm.hosted.worst_case_chars_per_token
            )
        total_exp, total_worst = total_exp + exp, total_worst + worst
        print(
            f"  {name:16} {len(prompts)} calls: expected ~${exp:.4f} (no caching, "
            f"chars/{CHARS_PER_TOKEN} tokens), worst case ${worst:.4f}"
        )
    print(f"  total: expected ~${total_exp:.4f}, worst case ${total_worst:.4f}")


def run_arm(
    name: str,
    thinking: ThinkingMode,
    agent: AgentConfig,
    prompts: list[tuple[str, LLMRequest]],
    meter: CostMeter,
) -> dict[str, Any]:
    client = make_client(agent, meter)
    rows: list[dict[str, Any]] = []
    for label, req in prompts:
        r = _arm_request(req, agent, thinking)
        row: dict[str, Any] = {"prompt": label, "schema": r.schema_name}
        try:
            resp = client.complete(r)
            err = None
        except LLMClientError as exc:
            resp, err = exc.response, str(exc)
        if resp is not None and err is None:
            try:
                OUTPUTS[r.schema_name].model_validate_json(resp.text)
            except ValidationError as exc:
                err = f"schema-invalid: {exc.errors()[0]['msg']}"
        u = resp.usage if resp is not None else None
        row.update(
            {
                "valid": err is None,
                "error": err,
                "reply": resp.text if resp is not None else None,
                "latency_s": resp.latency_s if resp is not None else None,
                "stop_reason": resp.stop_reason if resp is not None else None,
                "served_model": resp.served_model if resp is not None else None,
                "request_id": resp.request_id if resp is not None else None,
                "input_tokens": u.input_tokens if u else 0,
                "cache_write_tokens": u.cache_write_tokens if u else 0,
                "cache_read_tokens": u.cache_read_tokens if u else 0,
                "output_tokens": u.output_tokens if u else 0,
                "thinking_on": resp.thinking_on if resp is not None else False,
                "thinking_tokens": u.thinking_tokens if u else 0,
                "cost_usd": u.cost_usd if u else 0.0,
            }
        )
        rows.append(row)
        print(
            f"  {name:16} {label:22} {'ok ' if row['valid'] else 'BAD'} "
            f"{(row['latency_s'] or 0):6.2f}s in={row['input_tokens']:5d} "
            f"w={row['cache_write_tokens']:5d} r={row['cache_read_tokens']:5d} "
            f"out={row['output_tokens']:5d} think={row['thinking_tokens']:5d} "
            f"${row['cost_usd']:.5f}" + (f"  {err}" if err else "")
        )
    return {"arm": name, "thinking": thinking, **run_metadata(agent), "calls": rows}


def summarize(arm: dict[str, Any]) -> dict[str, Any]:
    rows = arm["calls"]
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    prompt = sum(r["input_tokens"] + r["cache_write_tokens"] + r["cache_read_tokens"] for r in rows)
    reads = sum(r["cache_read_tokens"] for r in rows)
    cost = sum(r["cost_usd"] for r in rows)
    n = len(rows)
    return {
        "arm": arm["arm"],
        "calls": n,
        "valid_rate": sum(r["valid"] for r in rows) / n,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "prompt_tokens_mean": prompt / n,
        "output_tokens_mean": sum(r["output_tokens"] for r in rows) / n,
        "thinking_tokens_mean": sum(r["thinking_tokens"] for r in rows) / n,
        "cache_read_share": reads / prompt if prompt else 0.0,
        "calls_with_cache_read": sum(r["cache_read_tokens"] > 0 for r in rows),
        "cost_usd_total": cost,
        "cost_usd_per_call": cost / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="make the API calls (costs money)")
    ap.add_argument("--cost-cap", type=float, default=1.0, help="$ cap for the whole probe")
    ap.add_argument("--out", type=Path, default=Path("results/probe_3b"))
    names = [name for name, _, _ in ARMS]
    ap.add_argument("--arms", nargs="+", default=names, choices=names, help="arms to run")
    args = ap.parse_args()

    base = load_agent()
    if SEED not in load_experiments().seeds.dev:
        raise SystemExit("the probe uses development seeds only")
    agents = {
        name: hosted_agent(base, model, thinking)
        for name, model, thinking in ARMS
        if name in args.arms
    }
    prompts = capture(hosted_agent(base, "claude-sonnet-5-5"))
    print(f"captured {len(prompts)} prompts (dev seed {SEED}, {MISMATCH} mismatch)")
    estimate(prompts, agents)
    if not args.yes:
        print("\nnot run: pass --yes to make the calls")
        return

    meter = CostMeter(args.cost_cap)
    arms: list[dict[str, Any]] = []
    started = datetime.now(UTC)
    try:
        for name, _, thinking in ARMS:
            if name not in agents:
                continue
            arms.append(run_arm(name, thinking, agents[name], prompts, meter))
    except HostedBackendFatalError as exc:
        print(f"\nstopped: {exc}")
    finally:
        summary = [summarize(a) for a in arms]
        out = out_path(args.out) / f"probe_{started:%Y%m%dT%H%M%SZ}.json"
        out.write_text(
            json.dumps(
                {
                    "kind": "phase3b_probe",
                    "started_utc": started.isoformat(),
                    "seed": SEED,
                    "mismatch": MISMATCH,
                    "prompts": [label for label, _ in prompts],
                    "spent_usd": meter.spent_usd,
                    "cost_cap_usd": args.cost_cap,
                    "summary": summary,
                    "arms": arms,
                },
                indent=1,
            )
        )
        print("\nsummary:")
        for s in summary:
            print(
                f"  {s['arm']:16} valid {s['valid_rate']:.0%}  p50 {s['latency_p50_s']:.2f}s "
                f"p95 {s['latency_p95_s']:.2f}s  prompt {s['prompt_tokens_mean']:.0f} "
                f"out {s['output_tokens_mean']:.0f} think {s['thinking_tokens_mean']:.0f}  "
                f"cache-read {s['cache_read_share']:.0%} ({s['calls_with_cache_read']}/"
                f"{s['calls']} calls)  ${s['cost_usd_per_call']:.5f}/call "
                f"${s['cost_usd_total']:.4f} total"
            )
        print(f"spent ${meter.spent_usd:.4f} of ${args.cost_cap:.2f} cap; written to {out}")


if __name__ == "__main__":
    main()
