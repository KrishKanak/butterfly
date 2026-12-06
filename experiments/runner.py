"""Run a set of episodes: in parallel threads, resumable, cost-capped (SPEC v0.4 §9.5).

Results go to ``<out>/<run-id>/episodes.jsonl``, one JSON line per finished episode,
appended under a lock; a re-run with the same run ID skips the keys already there. The
run's spend is kept in ``ledger.json`` and bounds the cost cap across resumes.

Episodes are independent; LLM episodes spend most of their time waiting on the API (local
compute is about 0.5 s per episode), so threads suffice. One client, response cache and
cost meter are shared, each thread-safe. Each LLM episode has a wall-time limit: past it the
planner uses A+ for the rest of the episode and the episode is flagged ``timed_out`` - it is
kept, reported and paired like any other (SPEC v0.4 §9.1). A cost-cap stop or a fatal
backend error stops the run: episodes in progress are discarded (a resume re-runs them,
replaying their earlier calls from the response cache at no cost).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.anthropic_client import HostedBackendFatalError
from agents.costs import CostCapReachedError, CostMeter
from agents.llm_clients import LLMClient
from agents.planner import LLMPlannerPolicy
from counterfactual.evaluate import Objective
from experiments.grid import EPISODES_FILE, LLM_VARIANTS, EpisodeKey
from experiments.policies import make_policy, with_budget
from experiments.records import base_record, llm_fields
from simulation.config import (
    AgentConfig,
    ScenariosConfig,
    WorldConfig,
    config_hash,
    decision_config_hash,
)
from simulation.runner import make_episode, run_episode
from telemetry import tracing

EXIT_OK, EXIT_COST_CAP, EXIT_FATAL = 0, 2, 3


@dataclass
class RunContext:
    """Everything an episode needs, shared by all worker threads."""

    run_id: str
    world: WorldConfig
    scenarios: ScenariosConfig
    objective: Objective
    agents: dict[str, AgentConfig]  # arm -> agent config (model selected); "-" for non-LLM
    metadata: dict[str, dict[str, Any]]  # arm -> run metadata recorded in every line
    client_for: Callable[[str], LLMClient]  # arm -> LLM client (shared or per episode)
    episode_timeout_s: float
    clock: Callable[[], float] = time.monotonic


@dataclass
class RunStore:
    """The run directory: append-only episode lines and the spend ledger."""

    dir: Path
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def episodes_path(self) -> Path:
        return self.dir / EPISODES_FILE

    @property
    def ledger_path(self) -> Path:
        return self.dir / "ledger.json"

    def done(self) -> dict[EpisodeKey, dict[str, Any]]:
        out: dict[EpisodeKey, dict[str, Any]] = {}
        if self.episodes_path.exists():
            for line in self.episodes_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[EpisodeKey.of(rec)] = rec
        return out

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record) + "\n"
        with self._lock, self.episodes_path.open("a") as fh:
            fh.write(line)

    def ledger(self, run_id: str) -> dict[str, Any]:
        if self.ledger_path.exists():
            return json.loads(self.ledger_path.read_text())
        return {
            "run_id": run_id,
            "spent_usd": 0.0,
            "unconfirmed_usd": 0.0,
            "spent_by_model_usd": {},
            "sessions": [],
        }

    def save_ledger(self, ledger: dict[str, Any]) -> None:
        with self._lock:
            tmp = self.ledger_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ledger, indent=1))
            tmp.replace(self.ledger_path)


def run_one(key: EpisodeKey, ctx: RunContext, trace_id: str | None = None) -> dict[str, Any]:
    """Play one episode and return its result line."""
    agent = with_budget(ctx.agents[key.arm], key.rollout_budget)
    ep = make_episode(ctx.world, ctx.scenarios, key.family, key.mismatch, key.seed)
    started = ctx.clock()

    def expired() -> bool:
        return ctx.clock() - started > ctx.episode_timeout_s

    llm = key.variant in LLM_VARIANTS
    client = ctx.client_for(key.arm) if llm else None
    pol = make_policy(key, ep, ctx.world, agent, ctx.objective, client, expired if llm else None)
    wall_start = time.perf_counter()
    with tracing.episode_scope(trace_id or "episode"):
        res = run_episode(ep, pol)
    wall = time.perf_counter() - wall_start
    terms = ctx.objective.terms(res.records, res.final_state.spend_usd)
    meta = {
        **ctx.metadata[key.arm],
        "decision_config_hash": decision_config_hash(agent),
        "agent_config_hash": config_hash(agent),
    }
    rec = base_record(
        key,
        ctx.run_id,
        meta,
        terms,
        ctx.objective.score(terms),
        wall,
        len(res.decisions),
        ep.config_hash,
    )
    if isinstance(pol, LLMPlannerPolicy):
        rec.update(llm_fields(pol))
    return rec


@dataclass
class RunOutcome:
    code: int
    finished: int
    message: str | None = None


def run_all(
    keys: Sequence[EpisodeKey],
    ctx: RunContext,
    store: RunStore,
    workers: int,
    meter: CostMeter | None = None,
    on_done: Callable[[dict[str, Any]], None] | None = None,
) -> RunOutcome:
    """Run the pending ``keys`` with ``workers`` threads. Stops at the cost cap or a fatal
    backend error (episodes in progress are discarded; a resume re-runs them)."""
    store.dir.mkdir(parents=True, exist_ok=True)
    done = store.done()
    pending = [k for k in keys if k not in done]
    ledger = store.ledger(ctx.run_id)
    session: dict[str, Any] = {
        "started_utc": datetime.now(UTC).isoformat(),
        "pending": len(pending),
    }
    ledger["sessions"].append(session)
    stop = threading.Event()
    outcome = RunOutcome(EXIT_OK, 0)
    lock = threading.Lock()

    def save() -> None:
        if meter is not None:
            ledger["spent_usd"] = meter.spent_usd
            ledger["unconfirmed_usd"] = meter.unconfirmed_usd
            ledger["spent_by_model_usd"] = dict(meter.by_model)
        store.save_ledger(ledger)

    def task(index: int, key: EpisodeKey) -> None:
        if stop.is_set():
            return
        try:
            rec = run_one(key, ctx, trace_id=f"ep-{index}")
        except CostCapReachedError as exc:
            _stop(EXIT_COST_CAP, f"stopped cleanly: {exc}")
            return
        except HostedBackendFatalError as exc:
            _stop(EXIT_FATAL, f"stopped: {exc}")
            return
        store.append(rec)
        save()
        with lock:
            outcome.finished += 1
        if on_done is not None:
            on_done(rec)

    def _stop(code: int, message: str) -> None:
        with lock:
            if outcome.code == EXIT_OK:
                outcome.code, outcome.message = code, message
        stop.set()

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(task, i, k) for i, k in enumerate(pending)]
            for f in futures:
                f.result()  # re-raises unexpected errors (bugs): never swallowed
    finally:
        session["ended_utc"] = datetime.now(UTC).isoformat()
        session["finished"] = outcome.finished
        session["stop"] = outcome.message
        save()
    return outcome
