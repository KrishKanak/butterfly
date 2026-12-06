"""MCP parity (SPEC.md §8.3): the same calls in-process and over MCP give identical outputs.

Two layers:

- **Session parity.** One ``CitySession`` is called directly, a twin (same episode) through
  the official SDK's in-memory MCP client. Every output's canonical JSON, structured content
  and error flag must match, and so must the decisions and the world. Covers every tool, every
  error, budget exhaustion, the call-limit fallback, a world-gate rejection, the end of the
  episode, and Hypothesis-generated call sequences.
- **Planner parity.** The in-process Variant D planner (mock LLM) runs an episode while every
  registry call it makes is recorded; replaying those calls over MCP must reproduce each tool
  output, each decision (source, plan, actions, gate verdict) and the whole world.

Mock LLM only; no network.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Any, TypeVar

import anyio
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from mcp import Client
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel

from agents.baselines import make_a_plus
from agents.llm_clients import HeuristicMock, LLMRequest, LLMResponse
from agents.schemas import CommitResult, ToolError
from agents.search import NoChangePolicy
from agents.tools import TOOL_IO, TOOL_NAMES, ToolRegistry, tool_output_json
from mcp_server.server import build_server, tool_list
from mcp_server.session import CALL_LIMIT_REASON, REJECTED_COMMITS_REASON, CitySession
from simulation import gate
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import SimState, canonical_json
from tests.llm_helpers import commit, final, objective, plan, planner, propose

T = TypeVar("T")
Call = tuple[str, dict[str, Any]]

# --------------------------------------------------------------------------- helpers


def _agent(
    agent: AgentConfig, rollout_budget: int | None = None, max_calls: int | None = None
) -> AgentConfig:
    search = agent.search
    if rollout_budget is not None:
        search = search.model_copy(update={"rollout_budget": rollout_budget})
    llm = agent.llm
    if max_calls is not None:
        llm = llm.model_copy(update={"max_tool_calls_per_decision": max_calls})
    return agent.model_copy(update={"search": search, "llm": llm})


def _session(ep: Episode, agent: AgentConfig, world: WorldConfig) -> CitySession:
    return CitySession(ep, agent, world, objective(world))


def _over_mcp(session: CitySession, fn: Callable[[Client], Awaitable[T]]) -> T:
    async def main() -> T:
        async with Client(build_server(session), raise_exceptions=True) as client:
            return await fn(client)

    return anyio.run(main)


def _mcp_calls(session: CitySession, calls: list[Call]) -> list[CallToolResult]:
    async def run(client: Client) -> list[CallToolResult]:
        return [await client.call_tool(name, args) for name, args in calls]

    return _over_mcp(session, run)


def _assert_same(name: str, direct: BaseModel, remote: CallToolResult) -> None:
    text = tool_output_json(direct)
    assert len(remote.content) == 1 and isinstance(remote.content[0], TextContent)
    assert remote.content[0].text == text, name
    assert remote.structured_content == json.loads(text), name
    assert remote.is_error == isinstance(direct, ToolError), name
    if not isinstance(direct, ToolError):
        assert isinstance(direct, TOOL_IO[name][1]), name


def _assert_sessions_equal(a: CitySession, b: CitySession) -> None:
    assert [d.model_dump() for d in a.decisions] == [d.model_dump() for d in b.decisions]
    assert a.day == b.day and a.done == b.done
    sa, sb = a._stepper, b._stepper  # pyright: ignore[reportPrivateUsage]
    assert canonical_json(sa.observations) == canonical_json(sb.observations)
    if a.done:
        ra, rb = sa.result(), sb.result()
        assert canonical_json((ra.records, ra.final_state, ra.decisions)) == canonical_json(
            (rb.records, rb.final_state, rb.decisions)
        )


def _parity(
    ep: Episode, agent: AgentConfig, world: WorldConfig, calls: list[Call]
) -> tuple[CitySession, list[BaseModel]]:
    """Run ``calls`` on a direct session and over MCP on a twin; assert identical."""
    direct = _session(ep, agent, world)
    remote = _session(ep, agent, world)
    outs = [direct.call(name, args) for name, args in calls]
    results = _mcp_calls(remote, calls)
    for (name, _), out, res in zip(calls, outs, results, strict=True):
        _assert_same(name, out, res)
    _assert_sessions_equal(direct, remote)
    return direct, outs


def _plan(restriction: int, repair: str | None = None, option: int | None = None) -> dict[str, Any]:
    return {"restriction": restriction, "repair": repair, "import_option": option}


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 0)


# --------------------------------------------------------------------------- the tool list


def test_tool_list_is_the_registry(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    tools = tool_list()
    assert [t.name for t in tools] == list(TOOL_NAMES)
    for t in tools:
        inp, out = TOOL_IO[t.name]
        assert t.input_schema == inp.model_json_schema()
        assert t.output_schema == out.model_json_schema()
        assert t.description

    async def listed(client: Client) -> list[str]:
        return [t.name for t in (await client.list_tools()).tools]

    assert _over_mcp(_session(ep, agent_cfg, world_cfg), listed) == list(TOOL_NAMES)


# --------------------------------------------------------------------------- session parity


def test_every_tool_and_error_matches(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """Every tool, every error path, and rollout-budget exhaustion (budget 4)."""
    agent = _agent(agent_cfg, rollout_budget=4)
    calls: list[Call] = [
        ("observe_world", {}),
        ("get_forecast", {}),
        ("list_actions", {}),
        ("get_history", {"days": 7}),
        ("no_such_tool", {}),
        ("observe_world", {"unexpected": 1}),  # invalid_input
        ("simulate_plan", {"plan": _plan(9), "n_samples": 1}),  # schema: invalid_input
        ("simulate_plan", {"plan": _plan(0, "no_such_repair"), "n_samples": 1}),  # invalid_plan
        ("simulate_plan", {"plan": _plan(1), "n_samples": 3}),
        ("simulate_plan", {"plan": _plan(1), "n_samples": 3}),  # already run: free
        ("simulate_plan", {"plan": _plan(2), "n_samples": 2}),  # needs 2, 1 left: exhausted
        ("simulate_plan", {"plan": _plan(2), "n_samples": 1}),  # uses the last rollout
        ("simulate_plan", {"plan": _plan(3), "n_samples": 1}),  # exhausted
        ("compare_plans", {"plan_ids": ["r1|-|-", "r2|-|-"]}),
        ("compare_plans", {"plan_ids": ["r1|-|-", "nonsense"]}),  # unknown_plan
        ("propose_commit", {"plan_id": "r3|-|-", "rationale": "x"}),  # not simulated: rejected
        ("propose_commit", {"plan_id": "r1|-|-", "rationale": "best paired mean"}),  # accepted
        ("observe_world", {}),  # the next decision
        ("get_history", {"days": 30}),
    ]
    direct, outs = _parity(ep, agent, world_cfg, calls)
    codes = [o.code for o in outs if isinstance(o, ToolError)]
    assert codes.count("budget_exhausted") == 2
    assert {"unknown_tool", "invalid_input", "invalid_plan", "unknown_plan"} <= set(codes)
    commits = [o for o in outs if isinstance(o, CommitResult)]
    assert [c.accepted for c in commits] == [False, True]
    assert len(direct.decisions) == 1 and direct.decisions[0].source == "llm"
    assert direct.decisions[0].rollouts_used == 4


def test_call_limit_falls_back_to_a_plus(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """A client that never commits: the call that hits the limit applies the A+ fallback."""
    agent = _agent(agent_cfg, max_calls=5)
    calls: list[Call] = [("observe_world", {}) for _ in range(6)]
    calls.append(("get_history", {"days": 30}))
    direct, outs = _parity(ep, agent, world_cfg, calls)
    assert isinstance(outs[5], ToolError) and outs[5].code == "call_limit"
    (decision,) = direct.decisions
    assert decision.source == "fallback" and decision.plan_id is None
    assert decision.fallback_reason == CALL_LIMIT_REASON
    obs0 = direct._stepper.observations[0]  # pyright: ignore[reportPrivateUsage]
    a_plus = make_a_plus(agent.static_rule, world_cfg).decide(obs0)
    assert decision.actions == [a.model_dump() for a in a_plus]
    history = json.loads(tool_output_json(outs[6]))
    assert history["decisions"][-1]["source"] == "fallback"


def test_one_rejected_commit_is_allowed(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """As in-process (one retry of an invalid output): a rejected commit, then an accepted one."""
    assert agent_cfg.llm.max_retries == 1
    calls: list[Call] = [
        ("simulate_plan", {"plan": _plan(1), "n_samples": 1}),
        ("propose_commit", {"plan_id": "r3|-|-", "rationale": "x"}),  # unsimulated: rejected
        ("propose_commit", {"plan_id": "r1|-|-", "rationale": "x"}),  # accepted
    ]
    direct, _ = _parity(ep, agent_cfg, world_cfg, calls)
    (decision,) = direct.decisions
    assert decision.source == "llm" and decision.plan_id == "r1|-|-"


def test_second_rejected_commit_falls_back_to_a_plus(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """A refused commit and a commit with invalid input: two rejections, so A+ applies."""
    calls: list[Call] = [
        ("propose_commit", {"plan_id": "r3|-|-"}),  # no rationale: invalid_input (rejected)
        ("propose_commit", {"plan_id": "r2|-|-", "rationale": "x"}),  # unsimulated: rejected
        ("get_history", {"days": 30}),  # the next decision
    ]
    direct, outs = _parity(ep, agent_cfg, world_cfg, calls)
    assert isinstance(outs[0], ToolError) and outs[0].code == "invalid_input"
    assert isinstance(outs[1], CommitResult) and not outs[1].accepted
    (decision,) = direct.decisions
    assert decision.source == "fallback" and decision.fallback_reason == REJECTED_COMMITS_REASON
    obs0 = direct._stepper.observations[0]  # pyright: ignore[reportPrivateUsage]
    a_plus = make_a_plus(agent_cfg.static_rule, world_cfg).decide(obs0)
    assert decision.actions == [a.model_dump() for a in a_plus]
    assert json.loads(tool_output_json(outs[2]))["decisions"][-1]["source"] == "fallback"


def _reject_on(monkeypatch: pytest.MonkeyPatch, day: int) -> None:
    real = gate.check

    def check(state: SimState, raw: Any, params: Any) -> gate.GateVerdict:
        verdict = real(state, raw, params)
        if state.day == day:
            return gate.GateVerdict(False, state, verdict.actions, "forced rejection (test)")
        return verdict

    monkeypatch.setattr(gate, "check", check)


def test_world_gate_rejection_uses_up_the_decision(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry accepts the commit; the world gate rejects it; the day still runs."""
    _reject_on(monkeypatch, 0)
    calls: list[Call] = [
        ("simulate_plan", {"plan": _plan(3), "n_samples": 1}),
        ("propose_commit", {"plan_id": "r3|-|-", "rationale": "restrict"}),
        ("observe_world", {}),
        ("get_history", {"days": 30}),
    ]
    direct, outs = _parity(ep, agent_cfg, world_cfg, calls)
    assert isinstance(outs[1], CommitResult) and outs[1].accepted
    (decision,) = direct.decisions
    assert decision.gate_accepted is False and decision.gate_reason == "forced rejection (test)"
    assert json.loads(tool_output_json(outs[2]))["restriction_level"] == 0  # nothing applied
    last = json.loads(tool_output_json(outs[3]))["decisions"][-1]
    assert last["gate_accepted"] is False and last["gate_reason"] == "forced rejection (test)"


def test_full_episode_then_episode_over(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig, tmp_path: Any
) -> None:
    """Committing the no-change baseline at every decision plays the world exactly as
    ``run_episode`` with the no-change policy; afterwards every call is ``episode_over``."""

    def baseline_calls(session: CitySession) -> Iterator[Call]:
        while session.registry is not None:
            yield (
                "propose_commit",
                {"plan_id": session.registry.baseline.plan_id, "rationale": "hold"},
            )

    direct = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg), tmp_path / "log")
    calls = [c for c in _drive(direct, baseline_calls)] + [("observe_world", {})]
    after = direct.call("observe_world", {})
    assert isinstance(after, ToolError) and after.code == "episode_over"
    remote = _session(ep, agent_cfg, world_cfg)
    results = _mcp_calls(remote, calls)
    last = results[-1].content[0]
    assert results[-1].is_error and isinstance(last, TextContent)
    assert json.loads(last.text)["code"] == "episode_over"
    _assert_sessions_equal(direct, remote)

    ref = run_episode(ep, NoChangePolicy())
    got = direct._stepper.result()  # pyright: ignore[reportPrivateUsage]
    assert canonical_json((got.records, got.final_state)) == canonical_json(
        (ref.records, ref.final_state)
    )
    summary = json.loads((tmp_path / "log" / "episode.json").read_text())
    assert summary["status"] == "complete" and summary["decisions"] == len(ref.decisions)
    lines = (tmp_path / "log" / "decisions.jsonl").read_text().splitlines()
    assert len(lines) == len(ref.decisions)


def _drive(session: CitySession, gen: Callable[[CitySession], Iterator[Call]]) -> list[Call]:
    """Call ``session`` with each call ``gen`` yields (it may look at the session)."""
    done: list[Call] = []
    for name, args in gen(session):
        session.call(name, args)
        done.append((name, args))
    return done


def test_silent_client_leaves_the_world_paused(
    ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig, tmp_path: Any
) -> None:
    session = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg), tmp_path)
    for _ in range(3):
        session.call("observe_world", {})
    assert session.day == 0 and not session.decisions
    session.write_summary()
    summary = json.loads((tmp_path / "episode.json").read_text())
    assert summary["status"] == "incomplete" and summary["open_decision_day"] == 0
    assert "score" not in summary


# --------------------------------------------------------------------------- random sequences

_PLANS = st.builds(
    _plan,
    st.integers(0, 4),
    st.sampled_from([None, "emergency_main", "north_trunk", "no_such_repair"]),
    st.sampled_from([None, 0, 1, 9]),
)
_IDS = st.sampled_from(["r0|-|-", "r1|-|-", "r2|-|-", "r3|-|-", "r0|emergency_main|-", "junk"])


def _no_args(name: str) -> Call:
    return (name, {})


def _history(days: int) -> Call:
    return ("get_history", {"days": days})


def _simulate(plan: dict[str, Any], n: int) -> Call:
    return ("simulate_plan", {"plan": plan, "n_samples": n})


def _compare(ids: list[str]) -> Call:
    return ("compare_plans", {"plan_ids": ids})


def _commit(plan_id: str) -> Call:
    return ("propose_commit", {"plan_id": plan_id, "rationale": "r"})


_CALLS: st.SearchStrategy[Call] = st.one_of(
    st.builds(
        _no_args, st.sampled_from(["observe_world", "get_forecast", "list_actions", "bogus"])
    ),
    st.builds(_history, st.integers(-1, 10)),
    st.builds(_simulate, _PLANS, st.integers(0, 3)),
    st.builds(_compare, st.lists(_IDS, max_size=3)),
    st.builds(_commit, _IDS),
)


@settings(
    max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(calls=st.lists(_CALLS, min_size=1, max_size=14))
def test_random_call_sequences_match(
    calls: list[Call], ep: Episode, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _parity(ep, _agent(agent_cfg, rollout_budget=5, max_calls=10), world_cfg, calls)


# --------------------------------------------------------------------------- planner parity


def _record_planner_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Call, str]]:
    """Record every registry call (and its output JSON) made while the patch is active."""
    log: list[tuple[Call, str]] = []
    real = ToolRegistry.call

    def call(self: ToolRegistry, name: str, args: Mapping[str, Any] | None = None) -> BaseModel:
        out = real(self, name, args)
        log.append(((name, dict(args or {})), tool_output_json(out)))
        return out

    monkeypatch.setattr(ToolRegistry, "call", call)
    return log


class RejectingMock:
    """A D 'model' that proposes three plans, then always commits r3 without simulating it:
    refused (invalid output), retried, refused again, so the planner falls back to A+ -
    unless r3 is the no-change baseline (after A+ set restriction 3), which is accepted."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.schema_name == "ProposePlans":
            text = propose(plan(1, n=1), plan(2, n=1), plan(1, option=0, n=1))
        elif request.schema_name == "DChoice":
            text = commit("r3|-|-")
        else:
            text = final("r3|-|-")
        return LLMResponse(text, 0, 0, True)


@pytest.mark.parametrize(
    ("family", "max_calls", "reject_day", "client"),
    [
        ("pipe_failure", None, None, "heuristic"),  # the planner commits every decision
        ("combined", None, 7, "heuristic"),  # the world gate rejects day 7's commit
        ("drought", 6, None, "heuristic"),  # the call limit is hit while simulating: A+
        ("demand_surge", None, None, "rejecting"),  # two refused commits: A+
    ],
)
def test_planner_tool_calls_replay_identically_over_mcp(
    family: str,
    max_calls: int | None,
    reject_day: int | None,
    client: str,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _agent(agent_cfg, max_calls=max_calls)
    if reject_day is not None:
        _reject_on(monkeypatch, reject_day)
    ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", 1)
    llm = HeuristicMock() if client == "heuristic" else RejectingMock()
    pol = planner(ep, "D", llm, agent, world_cfg)
    with monkeypatch.context() as m:
        log = _record_planner_calls(m)
        ref = run_episode(ep, pol)

    # The in-process decisions end in a commit, a call-limit fallback or a fallback after a
    # refused commit was retried: the ways an MCP client can end one (other invalid LLM
    # outputs have no MCP counterpart).
    for r in pol.records:
        reason = r.fallback_reason or ""
        assert r.source == "llm" or "call_limit" in reason or "rejected" in reason, reason
    if client == "rejecting":
        assert any(r.source == "fallback" for r in pol.records)
    if max_calls is not None:
        assert all(r.source == "fallback" for r in pol.records)
    if reject_day is not None:
        assert any(r.day == reject_day and r.gate_accepted is False for r in pol.records)

    session = _session(ep, agent, world_cfg)
    results = _mcp_calls(session, [c for c, _ in log])
    for ((name, _), text), res in zip(log, results, strict=True):
        assert isinstance(res.content[0], TextContent)
        assert res.content[0].text == text, name

    assert session.done
    got = session._stepper.result()  # pyright: ignore[reportPrivateUsage]
    assert canonical_json((got.records, got.final_state, got.decisions, got.observations)) == (
        canonical_json((ref.records, ref.final_state, ref.decisions, ref.observations))
    )
    assert len(session.decisions) == len(pol.records)
    for d, r in zip(session.decisions, pol.records, strict=True):
        assert (d.day, d.source, d.plan_id, d.actions) == (r.day, r.source, r.plan_id, r.actions)
        assert (d.gate_accepted, d.gate_reason) == (r.gate_accepted, r.gate_reason)
        assert d.tool_calls == r.tool_calls
        assert d.rollouts_used == r.rollouts_used
