"""What one episode's result line records (SPEC §9.6): key, configuration hashes, code version,
score with raw terms, timing, and for LLM variants calls, attempts, tokens, cost and the
decision records. Every reported number is computed from these lines."""

from __future__ import annotations

import dataclasses
import subprocess
from functools import cache
from typing import Any

from agents.planner import LLMPlannerPolicy
from counterfactual.evaluate import Terms
from experiments.grid import EpisodeKey
from simulation.config import CONFIG_DIR


@cache
def code_version() -> dict[str, Any]:
    """The git commit the run was made from, and whether the working tree had changes."""
    repo = CONFIG_DIR.parent

    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
        return out.stdout.strip()

    return {
        "git_commit": git("rev-parse", "HEAD") or None,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def base_record(
    key: EpisodeKey,
    run_id: str,
    meta: dict[str, Any],
    terms: Terms,
    raw_score: float,
    wall_s: float,
    decisions: int,
    config_hash: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        **key.as_dict(),
        **meta,
        **code_version(),
        "config_hash": config_hash,
        "raw_score": raw_score,
        "terms": dataclasses.asdict(terms),
        "wall_s": wall_s,
        "decisions": decisions,
        "timed_out": False,
        "timed_out_day": None,
    }


def llm_fields(pol: LLMPlannerPolicy) -> dict[str, Any]:
    """Calls, attempts, tokens, cost and the decision records of an LLM episode."""
    recs = pol.records
    calls = [c for r in recs for c in r.llm_calls]
    attempts = [a for c in calls for a in c.attempts]
    lat = [c.latency_s for c in calls if c.latency_s is not None]
    steps = sorted({c.schema_name for c in calls})
    day = pol.timed_out_day
    return {
        "timed_out": day is not None,
        "timed_out_day": day,
        "fallbacks": sum(r.source == "fallback" for r in recs),
        "timeout_fallbacks": sum(r.day >= day for r in recs) if day is not None else 0,
        "retries": sum(r.retries for r in recs),
        "llm_calls": len(calls),
        "cached_calls": sum(c.cached for c in calls),
        "invalid_calls": sum(not c.valid for c in calls),
        "runaway_calls": sum(c.runaway for c in calls),
        "calls_by_step": {s: sum(c.schema_name == s for c in calls) for s in steps},
        "runaway_by_step": {s: sum(c.runaway for c in calls if c.schema_name == s) for s in steps},
        "attempts": len(attempts),
        "retried_calls": sum(len(c.attempts) > 1 for c in calls),
        "attempt_timeouts": sum(a.outcome == "timeout" for a in attempts),
        "attempt_connection_errors": sum(a.outcome == "connection_error" for a in attempts),
        "attempt_http_errors": sum(a.outcome == "http_error" for a in attempts),
        "retry_wait_s": sum(a.wait_s for a in attempts),
        "input_tokens": sum(c.input_tokens for c in calls),
        "cache_write_tokens": sum(c.cache_write_tokens for c in calls),
        "cache_read_tokens": sum(c.cache_read_tokens for c in calls),
        "output_tokens": sum(c.completion_tokens for c in calls),
        "thinking_tokens": sum(c.thinking_tokens for c in calls),
        "cost_usd": sum(c.cost_usd for c in calls),
        "unconfirmed_usd": sum(c.unconfirmed_usd for c in calls),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "latency_max_s": max(lat) if lat else None,
        "rollouts_used": sum(r.rollouts_used for r in recs),
        "served_models": sorted({c.served_model for c in calls if c.served_model}),
        "decision_records": [r.model_dump(mode="json") for r in recs],
    }
