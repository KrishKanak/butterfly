"""No hidden state reaches the LLM planner: not through any tool, prompt or record.

Three angles: (1) hidden futures can be tampered without changing anything the planner
saw before they happen; (2) prompts and every tool output never name the scenario family
(nor say seed/family/scenario) and never contain the episode seed or the config hash; the
same holds for everything an MCP client receives (tool results, tool list, server info and
instructions), which also never carries a true parameter the planning model lacks, and
for every trace span, span event and resource attribute (which also carry no prompt or
reply text);
(3) structurally, the planner and the tool context cannot even receive world-side types.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
import typing
from collections.abc import Iterator

import anyio
import mcp.shared._otel as mcp_otel
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import Client
from mcp_types import TextContent
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from agents.llm_clients import HeuristicMock
from agents.planner import LLMPlannerPolicy
from agents.tools import DecisionContext, ToolRegistry, tool_output_json
from mcp_server.server import build_server
from mcp_server.session import CitySession
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import PipeFailure
from telemetry import tracing
from tests.llm_helpers import objective, planner

SEED = 918273  # distinctive, so a leaked seed is detectable in text
FORBIDDEN_TYPES = ("Episode", "SimState", "Exogenous", "PipeFailure", "MismatchDraw", "Noise")


def _decisions_before(pol: LLMPlannerPolicy, day: int) -> list[str]:
    return [r.model_dump_json() for r in pol.records if r.day < day]


@settings(max_examples=6, deadline=None)
@given(
    cutoff=st.integers(min_value=8, max_value=60),
    inflow_scale=st.floats(min_value=0.2, max_value=3.0),
    fail_offset=st.integers(min_value=1, max_value=20),
    variant=st.sampled_from(["B", "D"]),
)
def test_hidden_future_does_not_change_earlier_decisions(
    cutoff: int, inflow_scale: float, fail_offset: int, variant: str
) -> None:
    from simulation.config import load_agent, load_scenarios, load_world

    world, scen, agent = load_world(), load_scenarios(), load_agent()
    ep = make_episode(world, scen, "pipe_failure", "moderate", 3)
    exo = ep.exogenous
    keep_failure = exo.failure is not None and exo.failure.day < cutoff
    tampered = dataclasses.replace(
        exo,
        inflow_ml=exo.inflow_ml[:cutoff] + tuple(x * inflow_scale for x in exo.inflow_ml[cutoff:]),
        failure=exo.failure
        if keep_failure
        else PipeFailure(day=cutoff + fail_offset, leakage_increase=0.2, q_max_factor=0.3),
    )
    runs: list[list[str]] = []
    for e in (ep, dataclasses.replace(ep, exogenous=tampered)):
        pol = planner(e, variant, HeuristicMock(), agent, world)
        run_episode(e, pol)
        runs.append(_decisions_before(pol, cutoff))
    assert runs[0] and runs[0] == runs[1]


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    outputs: list[str] = []
    real = ToolRegistry.call

    def spy(
        self: ToolRegistry, name: str, args: typing.Mapping[str, typing.Any] | None = None
    ) -> BaseModel:
        out = real(self, name, args)
        outputs.append(tool_output_json(out))
        return out

    monkeypatch.setattr(ToolRegistry, "call", spy)
    yield outputs


@pytest.mark.parametrize("variant", ["B", "D"])
def test_no_family_seed_or_hash_in_prompts_or_tool_outputs(
    variant: str,
    captured: list[str],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    words = [*scenarios_cfg.families, "seed", "family", "scenario"]
    forbidden = re.compile("|".join(re.escape(w) for w in words), re.IGNORECASE)
    seed_re = re.compile(rf"(?<![\d.]){SEED}(?!\d)")
    assert forbidden.search("a Drought here") and seed_re.search(f"day {SEED},")  # self-check
    assert not seed_re.search(f"0.{SEED}5")  # a float that merely contains the digits
    for family in scenarios_cfg.families:
        ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", SEED)
        mock = HeuristicMock()
        pol = planner(ep, variant, mock, agent_cfg, world_cfg)
        run_episode(ep, pol)
        prompts = [m.content for r in mock.requests for m in r.messages]
        records = [r.model_dump_json(exclude={"model"}) for r in pol.records]
        texts = prompts + captured + records
        assert len(captured) > 4 * len(pol.records)
        for text in texts:
            assert not forbidden.search(text), forbidden.search(text)
            assert not seed_re.search(text)
            assert ep.config_hash not in text
        captured.clear()


def _annotation_text(obj: object) -> str:
    hints = typing.get_type_hints(obj)
    return " ".join(str(v) for v in hints.values())


def test_planner_and_tool_context_cannot_receive_world_types() -> None:
    ctx_types = _annotation_text(DecisionContext)
    init_types = _annotation_text(LLMPlannerPolicy.__init__)
    for name in FORBIDDEN_TYPES:
        assert name not in ctx_types, name
        assert name not in init_types, name
    assert "Episode" not in str(inspect.signature(ToolRegistry.__init__))


def test_episode_type_is_never_passed_to_the_planner_factory() -> None:
    from agents.planner import make_llm_planner

    assert "Episode" not in _annotation_text(make_llm_planner)
    assert Episode.__doc__ and "never hand this to a planner" in Episode.__doc__


# --------------------------------------------------------------------------- MCP (v0.3.3)


def _hidden_values(ep: Episode) -> list[str]:
    """Distinctive reprs of hidden truth: true parameters the planning model does not share,
    and the true failure severity. Only reprs with >= 8 significant digits are kept, so a
    match cannot be a coincidence (true parameters are often short nominal values)."""
    true, believed = ep.params, ep.planning_model.params
    out: list[str] = []
    for f in dataclasses.fields(true):
        value: object = getattr(true, f.name)
        model: object = getattr(believed, f.name)
        if isinstance(value, float) and value != model:
            out.append(repr(value))
    failure = ep.exogenous.failure
    if failure is not None:
        out += [repr(failure.leakage_increase), repr(failure.q_max_factor)]
    return [s for s in out if len(s.replace("0.", "").replace(".", "")) >= 8]


async def _play_over_mcp(client: Client) -> list[str]:
    """A scripted MCP client: every tool at every decision, commit the better of two plans."""
    tools = (await client.list_tools()).tools
    info = client.server_info
    texts = [
        client.instructions or "",
        json.dumps(info.model_dump(mode="json") if info else {}),
        json.dumps([t.model_dump(mode="json") for t in tools]),
    ]

    async def call(name: str, args: dict[str, typing.Any]) -> dict[str, typing.Any]:
        res = await client.call_tool(name, args)
        block = res.content[0]
        assert isinstance(block, TextContent)
        texts.append(block.text)
        return json.loads(block.text)

    while "code" not in await call("observe_world", {}):
        await call("get_forecast", {})
        await call("list_actions", {})
        await call("get_history", {"days": 30})
        sims = [
            await call("simulate_plan", {"plan": {"restriction": level}, "n_samples": 2})
            for level in (0, 3)
        ]
        await call("compare_plans", {"plan_ids": [s["plan_id"] for s in sims]})
        best = min(sims, key=lambda s: s["mean_score"])
        await call("propose_commit", {"plan_id": best["plan_id"], "rationale": "lower mean"})
    return texts


def test_no_family_seed_hash_or_true_parameters_over_mcp(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    words = [*scenarios_cfg.families, "seed", "family", "scenario"]
    forbidden = re.compile("|".join(re.escape(w) for w in words), re.IGNORECASE)
    seed_re = re.compile(rf"(?<![\d.]){SEED}(?!\d)")
    checked = 0
    for family in scenarios_cfg.families:
        ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", SEED)
        hidden = _hidden_values(ep)
        checked += len(hidden)
        session = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg))
        texts = anyio.run(_play_session, session)
        assert session.done and len(texts) > 7 * len(session.decisions)
        for text in texts:
            assert not forbidden.search(text), forbidden.search(text)
            assert not seed_re.search(text)
            assert ep.config_hash not in text
            for value in hidden:
                assert value not in text, value
    assert checked, "no distinctive hidden values were checked"


async def _play_session(session: CitySession) -> list[str]:
    async with Client(build_server(session), raise_exceptions=True) as client:
        return await _play_over_mcp(client)


# --------------------------------------------------------------------------- traces (v0.3.3)


def _span_texts(spans: typing.Sequence[ReadableSpan]) -> list[str]:
    """Every name, attribute (key and value), event and resource attribute of ``spans``."""
    out: list[str] = []
    for s in spans:
        out.append(s.name)
        out += [f"{k}={v}" for k, v in (s.attributes or {}).items()]
        for e in s.events:
            out.append(e.name)
            out += [f"{k}={v}" for k, v in (e.attributes or {}).items()]
        out += [f"{k}={v}" for k, v in s.resource.attributes.items()]
    return out


def test_no_family_seed_hash_true_parameters_or_prompt_text_in_traces(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    words = [*scenarios_cfg.families, "seed", "family", "scenario"]
    forbidden = re.compile("|".join(re.escape(w) for w in words), re.IGNORECASE)
    seed_re = re.compile(rf"(?<![\d.]){SEED}(?!\d)")
    exporter = InMemorySpanExporter()
    provider = tracing.configure(exporter, resource={"butterfly.run.id": "leak-test"})
    # The MCP SDK's own request spans (gen_ai.tool.name etc.) go to the same exporter.
    monkeypatch.setattr(mcp_otel, "_tracer", provider.get_tracer("mcp-python-sdk"))
    try:
        checked = 0
        for family in scenarios_cfg.families:
            ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", SEED)
            hidden = _hidden_values(ep)
            checked += len(hidden)
            messages: list[str] = []
            for variant in ("B", "D"):
                mock = HeuristicMock()
                pol = planner(ep, variant, mock, agent_cfg, world_cfg)
                with tracing.episode_scope("ep-0"):
                    run_episode(ep, pol)
                messages += [m.content for r in mock.requests for m in r.messages]
                messages += [
                    m.content
                    for r in pol.records
                    for m in (r.transcript or [])
                    if m.role == "assistant"
                ]
            session = CitySession(ep, agent_cfg, world_cfg, objective(world_cfg), episode_id="ep-1")
            anyio.run(_play_session, session)
            spans = exporter.get_finished_spans()
            assert any(s.name.startswith("chat ") for s in spans)
            assert any(_is_sdk_span(s) for s in spans), "MCP SDK spans were not captured"
            snippets = {m.strip()[:40] for m in messages if len(m.strip()) >= 40}
            for text in _span_texts(spans):
                assert not forbidden.search(text), (text, forbidden.search(text))
                assert not seed_re.search(text), text
                assert ep.config_hash not in text
                for value in hidden:
                    assert value not in text, value
                for snippet in snippets:
                    assert snippet not in text, snippet
            exporter.clear()
        assert checked
    finally:
        tracing.shutdown()


def _is_sdk_span(span: ReadableSpan) -> bool:
    return any(k.startswith("mcp.") for k in (span.attributes or {}))
