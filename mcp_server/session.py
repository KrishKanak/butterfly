"""One episode of the city, played by an external client through the MCP tools (SPEC §8.3).

The session owns the authoritative world (an ``EpisodeStepper``) and, per decision, a
``ToolRegistry`` built by the same ``DecisionMemory`` the in-process planner uses, with
Variant D's tool set and limits. It behaves like the in-process planner (v0.3.3):

- **Accepted ``propose_commit``** ends the decision: the committed plan's actions go to the
  world's decision gate (``gate.check``), the world runs to the next replan point, and the
  next call is answered by that decision's registry. The tool output is the registry's
  ``CommitResult`` unchanged.
- **The world gate rejects the commit:** the decision is used up, nothing is applied and the
  day runs, exactly as in-process. The verdict reaches the client through ``get_history``.
- **Rollout budget runs out:** ``simulate_plan`` returns ``budget_exhausted`` (nothing
  charged); the no-change baseline and any simulated plan can still be committed.
- **Rejected commit** (a ``propose_commit`` the registry refuses, e.g. an unsimulated plan):
  in-process this is an invalid LLM output, retried ``llm.max_retries`` (1) times; so over
  MCP one rejected commit per decision is allowed and the next one applies the A+ fallback.
- **No commit:** the registry's tool-call limit bounds a decision as in-process. The call
  that returns ``call_limit`` ends the decision with the Variant A+ fallback (zero rollouts,
  ``source="fallback"``). A client that stops calling leaves the world paused (no time
  passes); if the session closes first, the episode is logged as incomplete.
- **After day 90** every call returns ``episode_over``.

Nothing returned to the client names the scenario family, the seed or the config hash, or
carries true parameters, hidden inflows or future disruptions: tool outputs come only from
the registry, which is built from planner-side data.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from opentelemetry.trace import Span
from pydantic import BaseModel, ConfigDict

from agents.baselines import make_a_plus
from agents.context import DecisionMemory, DecisionSource, registry_spec
from agents.schemas import ToolCallRecord, ToolError
from agents.tools import ToolRegistry
from counterfactual.evaluate import Objective
from simulation.actions import Action
from simulation.config import AgentConfig, WorldConfig
from simulation.forecast import Forecaster
from simulation.runner import DecisionPoint, Episode, EpisodeStepper
from telemetry import tracing

CALL_LIMIT_REASON = "tool call limit reached without an accepted commit"
REJECTED_COMMITS_REASON = "propose_commit rejected more often than the retry allowance"


class SessionDecision(BaseModel):
    """One decision made over MCP, as logged (never sent to the client)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    day: int
    replan_reason: str
    source: DecisionSource
    plan_id: str | None
    actions: list[dict[str, Any]]
    fallback_reason: str | None
    tool_calls: list[ToolCallRecord]
    rollouts_used: int
    rollout_budget: int
    gate_accepted: bool
    gate_reason: str | None


class CitySession:
    """The world plus one registry per decision; every tool call goes through ``call``.

    Calls are synchronous and complete before the next is handled, so a decision cannot
    interleave with another.
    """

    def __init__(
        self,
        ep: Episode,
        agent: AgentConfig,
        world: WorldConfig,
        objective: Objective,
        log_dir: Path | None = None,
        episode_id: str = "mcp",
    ) -> None:
        """``episode_id`` tags this session's traces; it must not reveal family or seed."""
        self._ep = ep
        self._episode_id = episode_id
        self._span: Span | None = None
        self._objective = objective
        self._stepper = EpisodeStepper(ep)
        self._memory = DecisionMemory(
            registry_spec(
                "D",
                agent,
                world,
                objective,
                ep.planning_model,
                Forecaster(ep.forecast_model, ep.seed),
                ep.forecast_model,
                ep.config_hash,
            )
        )
        self._fallback = make_a_plus(agent.static_rule, world)
        # Rejected commits tolerated per decision: the planner's retry allowance for invalid
        # outputs (llm.max_retries); one more falls back to A+, as in-process.
        self._max_rejected_commits = agent.llm.max_retries
        self._rejected_commits = 0
        self._fed = 0  # daily observations already given to the memory
        self._point: DecisionPoint | None = None
        self._registry: ToolRegistry | None = None
        self.decisions: list[SessionDecision] = []
        self._log_dir = log_dir
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "decisions.jsonl").write_text("")
        self._advance()

    # ------------------------------------------------------------------ public

    @property
    def done(self) -> bool:
        return self._stepper.done

    @property
    def day(self) -> int | None:
        """The day of the open decision, or None once the episode is over."""
        return None if self._point is None else self._point.day

    @property
    def registry(self) -> ToolRegistry | None:
        """The open decision's registry (None once the episode is over)."""
        return self._registry

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> BaseModel:
        """Run one tool call; close the decision if it committed, hit the call limit, or
        exceeded the rejected-commit allowance."""
        reg, point = self._registry, self._point
        if reg is None or point is None:
            return ToolError(tool=name, code="episode_over", message="the episode has ended")
        with tracing.activate(self._span_or_raise(), end_on_exit=False):
            out = reg.call(name, args)
        if reg.committed is not None:
            plan = reg.committed
            self._close(point, reg, plan.actions(), "llm", plan.plan_id, None)
        elif isinstance(out, ToolError) and out.code == "call_limit":
            actions = list(self._fallback.decide(point.obs))
            self._close(point, reg, actions, "fallback", None, CALL_LIMIT_REASON)
        elif name == "propose_commit":  # not accepted: a CommitResult refusal or a ToolError
            self._rejected_commits += 1
            if self._rejected_commits > self._max_rejected_commits:
                actions = list(self._fallback.decide(point.obs))
                self._close(point, reg, actions, "fallback", None, REJECTED_COMMITS_REASON)
        return out

    def summary(self) -> dict[str, Any]:
        """Run metadata and, once finished, the outcome (for the log; never for the client)."""
        out: dict[str, Any] = {
            "status": "complete" if self.done else "incomplete",
            "family": self._ep.family,
            "seed": self._ep.seed,
            "mismatch_level": self._ep.mismatch_level,
            "config_hash": self._ep.config_hash,
            "decisions": len(self.decisions),
            "open_decision_day": self.day,
        }
        if self.done:
            res = self._stepper.result()
            terms = self._objective.terms(res.records, res.final_state.spend_usd)
            out["score"] = self._objective.score(terms)
            out["terms"] = dataclasses.asdict(terms)
        return out

    def close(self) -> None:
        """End the session: an open decision's span is ended as open, the summary written."""
        if self._span is not None:
            self._span.set_attribute("butterfly.decision.open", True)
            self._span.end()
            self._span = None
        self.write_summary()

    def write_summary(self) -> None:
        if self._log_dir is not None:
            text = json.dumps(self.summary(), indent=2, default=_jsonable)
            (self._log_dir / "episode.json").write_text(text + "\n")

    # ------------------------------------------------------------------ internals

    def _close(
        self,
        point: DecisionPoint,
        reg: ToolRegistry,
        actions: Sequence[Action],
        source: DecisionSource,
        plan_id: str | None,
        fallback_reason: str | None,
    ) -> None:
        """Same order as the in-process loop: record, world gate, verdict, next point."""
        self._memory.record_decision(point.day, plan_id, source)
        verdict = self._stepper.apply(actions)
        self._memory.on_gate_verdict(point.day, verdict.accepted, verdict.reason)
        span = self._span_or_raise()
        span.set_attributes(
            tracing.decision_outcome(
                source=source,
                plan_id=plan_id,
                rollouts_used=reg.budget.used,
                rollout_budget=reg.ctx.rollout_budget,
                tool_calls=len(reg.calls),
                llm_calls=0,  # the client's model calls are not visible to the server
                retries=0,
                fallback_reason=fallback_reason,
            )
        )
        span.end()
        tracing.record_gate_verdict(span, point.day, verdict.accepted, verdict.reason)
        self._span = None
        decision = SessionDecision(
            day=point.day,
            replan_reason=point.reason,
            source=source,
            plan_id=plan_id,
            actions=[a.model_dump() for a in actions],
            fallback_reason=fallback_reason,
            tool_calls=list(reg.calls),
            rollouts_used=reg.budget.used,
            rollout_budget=reg.ctx.rollout_budget,
            gate_accepted=verdict.accepted,
            gate_reason=verdict.reason,
        )
        self.decisions.append(decision)
        if self._log_dir is not None:
            with (self._log_dir / "decisions.jsonl").open("a") as f:
                f.write(decision.model_dump_json() + "\n")
        self._advance()

    def _advance(self) -> None:
        self._rejected_commits = 0
        self._point = self._stepper.next_decision()
        for obs in self._stepper.observations[self._fed :]:
            self._memory.observe_day(obs)
        self._fed = len(self._stepper.observations)
        if self._point is None:
            self._registry = None
            self.write_summary()
            return
        extra = {tracing.EPISODE_ID: self._episode_id}
        self._span = tracing.start_decision("D", self._point.day, "mcp", extra)
        with tracing.activate(self._span, end_on_exit=False):
            self._registry = self._memory.registry(self._point.obs)

    def _span_or_raise(self) -> Span:
        if self._span is None:
            raise RuntimeError("no decision is open")
        return self._span


def _jsonable(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"not JSON-serializable: {type(value).__name__}")
