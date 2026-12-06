"""Tracing (SPEC.md §8.5): one trace per decision; every LLM call and tool call is a span.

Spans are captured with the OpenTelemetry SDK's in-memory exporter; mock LLM only.
"""

from __future__ import annotations

import importlib
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.llm_clients import HeuristicMock
from agents.schemas import DecisionRecord
from mcp_server.server import build_server
from mcp_server.session import CitySession
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import make_episode, run_episode
from telemetry import tracing
from tests.llm_helpers import objective, planner


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracing.configure(exporter)
    yield exporter
    tracing.shutdown()


def _by_trace(spans: tuple[ReadableSpan, ...]) -> dict[int, list[ReadableSpan]]:
    out: dict[int, list[ReadableSpan]] = defaultdict(list)
    for s in spans:
        assert s.context is not None
        out[s.context.trace_id].append(s)
    return out


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _decision_traces(spans: tuple[ReadableSpan, ...]) -> dict[int, list[ReadableSpan]]:
    """Traces keyed by decision day; each holds exactly one root decision span."""
    out: dict[int, list[ReadableSpan]] = {}
    for trace_spans in _by_trace(spans).values():
        roots = [s for s in trace_spans if s.name.startswith("invoke_agent ")]
        assert len(roots) == 1 and roots[0].parent is None
        out[_attrs(roots[0])["butterfly.decision.day"]] = trace_spans
    return out


def test_semconv_keys_match_the_published_conventions() -> None:
    # The incubating GenAI module ships no type stubs; import it dynamically.
    semconv = importlib.import_module(
        "opentelemetry.semconv._incubating.attributes.gen_ai_attributes"
    )
    for name in dir(tracing):
        if name.startswith("GEN_AI_"):
            assert getattr(tracing, name) == getattr(semconv, name), name


def test_tracing_is_a_no_op_until_configured() -> None:
    tracing.shutdown()
    with tracing.tool_span("observe_world") as span:
        assert not span.is_recording()


def _check_in_process(records: list[DecisionRecord], spans: tuple[ReadableSpan, ...]) -> None:
    traces = _decision_traces(spans)
    assert sorted(traces) == [r.day for r in records]
    for rec in records:
        tr = traces[rec.day]
        root = next(s for s in tr if s.name.startswith("invoke_agent "))
        a = _attrs(root)
        assert a["gen_ai.operation.name"] == "invoke_agent"
        assert a["butterfly.interface"] == "in_process"
        assert a["butterfly.decision.source"] == rec.source
        assert a.get("butterfly.decision.plan_id") == rec.plan_id
        assert a["butterfly.rollouts.used"] == rec.rollouts_used

        tools = sorted(
            (s for s in tr if s.name.startswith("execute_tool ")),
            key=lambda s: _attrs(s)["butterfly.tool.call_index"],
        )
        assert [_attrs(s)["gen_ai.tool.name"] for s in tools] == [c.name for c in rec.tool_calls]
        for s, c in zip(tools, rec.tool_calls, strict=True):
            assert _attrs(s)["butterfly.tool.ok"] == c.ok
            assert _attrs(s)["butterfly.rollouts.charged"] == c.rollouts_charged
            assert _attrs(s).get("butterfly.tool.error_code") == c.error_code

        chats = sorted(
            (s for s in tr if s.name.startswith("chat ")), key=lambda s: s.start_time or 0
        )
        assert len(chats) == len(rec.llm_calls)
        for s, c in zip(chats, rec.llm_calls, strict=True):
            sa = _attrs(s)
            assert sa["gen_ai.operation.name"] == "chat"
            assert sa["gen_ai.provider.name"] == tracing.PROVIDER_MOCK
            assert sa["butterfly.llm.stage"] == c.stage
            assert sa["gen_ai.usage.input_tokens"] == c.prompt_tokens
            assert sa["gen_ai.usage.output_tokens"] == c.completion_tokens
            assert sa["butterfly.llm.valid"] == c.valid
            assert sa["butterfly.llm.prompt_hash"] == c.prompt_hash

        (gate_span,) = [s for s in tr if s.name == "decision_gate"]
        assert gate_span.parent is not None and gate_span.parent.span_id == root.context.span_id  # type: ignore[union-attr]
        assert _attrs(gate_span)["butterfly.gate.accepted"] == rec.gate_accepted


@pytest.mark.parametrize("variant", ["B", "D"])
def test_every_llm_and_tool_call_is_a_span_in_its_decisions_trace(
    variant: str,
    spans: InMemorySpanExporter,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 2)
    pol = planner(ep, variant, HeuristicMock(), agent_cfg, world_cfg)
    with tracing.episode_scope("ep-test"):
        run_episode(ep, pol)
    got = spans.get_finished_spans()
    _check_in_process(pol.records, got)
    roots = [s for s in got if s.name.startswith("invoke_agent ")]
    assert all(_attrs(s)[tracing.EPISODE_ID] == "ep-test" for s in roots)


def test_call_limit_fallback_is_traced(
    spans: InMemorySpanExporter,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    llm = agent_cfg.llm.model_copy(update={"max_tool_calls_per_decision": 6})
    agent = agent_cfg.model_copy(update={"llm": llm})
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 1)
    pol = planner(ep, "D", HeuristicMock(), agent, world_cfg)
    run_episode(ep, pol)
    assert all(r.source == "fallback" for r in pol.records)
    _check_in_process(pol.records, spans.get_finished_spans())


def test_mcp_session_decisions_are_traced(
    spans: InMemorySpanExporter,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "combined", "moderate", 2)
    session = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg), episode_id="ep-mcp")

    async def play(client: Client) -> None:
        for _ in range(3):  # three decisions, then leave one open
            await client.call_tool("observe_world", {})
            await client.call_tool("simulate_plan", {"plan": {"restriction": 2}, "n_samples": 2})
            await client.call_tool("propose_commit", {"plan_id": "r2|-|-", "rationale": "r"})
        await client.call_tool("get_history", {"days": 30})

    async def main() -> None:
        async with Client(build_server(session), raise_exceptions=True) as client:
            await play(client)

    anyio.run(main)
    session.close()
    traces = _decision_traces(spans.get_finished_spans())
    assert len(traces) == 4  # three closed decisions and the open one
    for d in session.decisions:
        tr = traces[d.day]
        root = next(s for s in tr if s.name.startswith("invoke_agent "))
        a = _attrs(root)
        assert a["butterfly.interface"] == "mcp" and a[tracing.EPISODE_ID] == "ep-mcp"
        assert a["butterfly.decision.source"] == d.source
        tools = [s for s in tr if s.name.startswith("execute_tool ")]
        assert len(tools) == len(d.tool_calls) == 3
        (gate_span,) = [s for s in tr if s.name == "decision_gate"]
        assert _attrs(gate_span)["butterfly.gate.accepted"] == d.gate_accepted
    open_day = max(traces)
    root = next(s for s in traces[open_day] if s.name.startswith("invoke_agent "))
    assert _attrs(root)["butterfly.decision.open"] is True


def test_jsonl_exporter_writes_one_span_per_line(
    tmp_path: Path, world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    path = tmp_path / "traces.jsonl"
    tracing.configure_jsonl(path, resource={"butterfly.run.id": "test-run"})
    try:
        ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
        session = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg))
        session.call("observe_world", {})
        session.call("propose_commit", {"plan_id": "r0|-|-", "rationale": "r"})
    finally:
        tracing.shutdown()
    rows = tracing.read_jsonl(path)
    names = [r["name"] for r in rows]
    assert names.count("execute_tool observe_world") == 1
    assert names.count("decision_gate") == 1
    assert all(r["resource"]["attributes"]["butterfly.run.id"] == "test-run" for r in rows)
    assert all(json.dumps(r) for r in rows)
