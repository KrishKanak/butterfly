"""Anthropic client on a fake HTTP transport: no network, no real key, no cost.

Covers the request shape (structured outputs, cache breakpoints, thinking settings, no
sampling parameters), token and cost accounting, error mapping, the cost cap, and that
neither the API key nor thinking content ever reaches records, caches or messages.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from agents.anthropic_client import AnthropicClient, HostedBackendFatalError
from agents.costs import CostCapReachedError, CostMeter, price_usd
from agents.llm_clients import (
    CachedClient,
    ChatMessage,
    LLMClientError,
    LLMRequest,
    ResponseCache,
)
from agents.prompts import SYSTEM_B, schema_json
from agents.schemas import BCommit, ProposePlans
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import make_episode
from tests.llm_helpers import b_commit, commit, first_obs, plan, planner, propose

SONNET, HAIKU, OPUS = "claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"
FAKE_KEY = "sk-ant-test-0123456789-NOT-A-REAL-KEY"
SECRET_THOUGHT = "PRIVATE-REASONING-MUST-NOT-BE-STORED"

Handler = Callable[[httpx2.Request], httpx2.Response]


def _message(
    text: str,
    model: str = SONNET,
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    thinking: bool = False,
    stop_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if thinking:
        content.append({"type": "thinking", "thinking": SECRET_THOUGHT, "signature": "sig"})
    content.append({"type": "text", "text": text})
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": usage
        or {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_creation_input_tokens": 2000,
            "cache_read_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 0},
            "output_tokens_details": {"thinking_tokens": 0},
        },
    }


class FakeAPI:
    """Records request bodies and headers; answers with queued (status, body) pairs."""

    def __init__(self, replies: list[tuple[int, dict[str, Any]]]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []
        self.api_keys: list[str | None] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        auth = request.headers.get("authorization", "")
        self.api_keys.append(auth.removeprefix("Bearer ") or None)
        status, body = self.replies.pop(0)
        return httpx2.Response(status, json=body, headers={"request-id": "req_test"})


def _client(
    agent: AgentConfig, api: Handler, cap_usd: float = 5.0
) -> tuple[AnthropicClient, CostMeter]:
    meter = CostMeter(cap_usd)
    hosted = agent.llm.hosted.model_copy(update={"http_retries": 0})
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(api))
    return AnthropicClient(hosted, meter, FAKE_KEY, http_client=http), meter


def _request(
    model: str = SONNET,
    output: type[ProposePlans] | type[BCommit] = BCommit,
    thinking: str | None = None,
    cache_conversation: bool = False,
    turns: tuple[ChatMessage, ...] = (ChatMessage("user", "context"),),
) -> LLMRequest:
    return LLMRequest(
        messages=(ChatMessage("system", SYSTEM_B), *turns),
        schema_name=output.__name__,
        model=model,
        temperature=0.0,
        max_tokens=1024,
        output_schema=schema_json(output),
        effort="medium",
        thinking=thinking,  # type: ignore[arg-type]
        cache_conversation=cache_conversation,
    )


# --------------------------------------------------------------------------- request shape


def test_request_uses_structured_output_caching_and_no_sampling_params(
    agent_cfg: AgentConfig,
) -> None:
    api = FakeAPI([(200, _message(b_commit(3)))])
    client, _ = _client(agent_cfg, api)
    client.complete(_request())
    body = api.bodies[0]
    assert api.api_keys == [FAKE_KEY]  # sent as the auth header, and nowhere else (below)
    assert not {"temperature", "top_p", "top_k"} & set(body)
    assert body["model"] == SONNET and body["max_tokens"] == 1024
    assert body["thinking"] == {"type": "between_tools"}
    assert body["output_config"]["effort"] == "medium"
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert body["system"] == [
        {"type": "text", "text": SYSTEM_B, "cache_control": {"type": "ephemeral", "ttl": "5m"}}
    ]
    # Without cache_conversation only the static system block carries a breakpoint.
    assert "cache_control" not in body["messages"][-1]["content"][-1]


def test_restriction_is_an_enum_in_the_sent_schema(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([(200, _message(b_commit(3)))])
    client, _ = _client(agent_cfg, api)
    client.complete(_request())
    assert '"enum":[0,1,2,3]' in json.dumps(api.bodies[0], separators=(",", ":"))


def test_haiku_turns_thinking_off_with_disabled(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([(200, _message(b_commit(3), model=HAIKU))])
    client, _ = _client(agent_cfg, api)
    client.complete(_request(model=HAIKU))
    assert api.bodies[0]["thinking"] == {"type": "disabled"}


def test_opus_always_runs_adaptive_thinking(agent_cfg: AgentConfig) -> None:
    # Opus 5.5 rejects both thinking-off forms, so even with thinking "off" configured the
    # request asks for adaptive thinking, and the call is recorded as thinking on.
    assert agent_cfg.llm.hosted.thinking == "off"
    assert agent_cfg.llm.hosted.effective_thinking(OPUS) == "adaptive"
    assert agent_cfg.llm.hosted.effective_thinking(SONNET) == "off"
    api = FakeAPI([(200, _message(b_commit(3), model=OPUS, thinking=True))])
    client, _ = _client(agent_cfg, api)
    resp = client.complete(_request(model=OPUS))
    assert api.bodies[0]["thinking"] == {"type": "adaptive"}
    assert api.bodies[0]["output_config"]["effort"] == "medium"
    assert resp.thinking_on and SECRET_THOUGHT not in resp.text


def test_opus_cost_uses_its_own_prices(agent_cfg: AgentConfig) -> None:
    usage = {
        "input_tokens": 100,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 2000,
        "output_tokens": 300,
    }
    api = FakeAPI([(200, _message(b_commit(3), model=OPUS, usage=usage))])
    client, meter = _client(agent_cfg, api)
    resp = client.complete(_request(model=OPUS))
    expected = (100 * 4.00 + 1000 * 5.00 + 2000 * 0.20 + 300 * 20.00) / 1e6
    assert resp.usage is not None and resp.usage.cost_usd == pytest.approx(expected)
    assert meter.by_model == {OPUS: pytest.approx(expected)}


def test_conversation_breakpoint_on_latest_message(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([(200, _message(propose(plan(3, n=5))))])
    client, _ = _client(agent_cfg, api)
    turns = (
        ChatMessage("user", "a"),
        ChatMessage("assistant", "{}"),
        ChatMessage("user", "b"),
    )
    client.complete(_request(output=ProposePlans, cache_conversation=True, turns=turns))
    msgs = api.bodies[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert all("cache_control" not in m["content"][-1] for m in msgs[:-1])


def test_request_must_start_with_one_system_message(agent_cfg: AgentConfig) -> None:
    client, _ = _client(agent_cfg, FakeAPI([]))
    bad = LLMRequest((ChatMessage("user", "x"),), "BCommit", SONNET, 0.0, 64)
    with pytest.raises(ValueError, match="system"):
        client.complete(bad)


def test_unknown_model_is_fatal_before_any_call(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([])
    client, _ = _client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError, match="price table"):
        client.complete(_request(model="claude-unknown"))
    assert api.bodies == []


# --------------------------------------------------------------------------- tokens and cost


def test_tokens_and_cost_from_reported_usage(agent_cfg: AgentConfig) -> None:
    usage = {
        "input_tokens": 300,
        "output_tokens": 80,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 2000,
        "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 0},
        "output_tokens_details": {"thinking_tokens": 0},
    }
    api = FakeAPI([(200, _message(b_commit(2), usage=usage))])
    client, meter = _client(agent_cfg, api)
    r = client.complete(_request())
    assert r.usage is not None
    assert (r.usage.input_tokens, r.usage.cache_write_tokens, r.usage.cache_read_tokens) == (
        300,
        1000,
        2000,
    )
    assert (r.prompt_tokens, r.completion_tokens, r.tokens_estimated) == (3300, 80, False)
    # Sonnet 5.5: $2 input, $2.50 5-minute write, $0.10 read, $10 output per million tokens.
    expected = (300 * 2.00 + 1000 * 2.50 + 2000 * 0.10 + 80 * 10.00) / 1e6
    assert r.usage.cost_usd == pytest.approx(expected)
    assert meter.spent_usd == pytest.approx(expected) and meter.calls == 1
    assert r.served_model == SONNET and r.request_id == "req_test"
    assert r.latency_s is not None and r.latency_s >= 0


def test_price_usd_uses_each_rate(agent_cfg: AgentConfig) -> None:
    p = agent_cfg.llm.hosted.models[HAIKU].prices_usd_per_mtok
    assert price_usd(p, 1_000_000, 0, 0, 0, 0) == pytest.approx(0.10)
    assert price_usd(p, 0, 1_000_000, 0, 0, 0) == pytest.approx(0.125)
    assert price_usd(p, 0, 0, 1_000_000, 0, 0) == pytest.approx(0.20)
    assert price_usd(p, 0, 0, 0, 1_000_000, 0) == pytest.approx(0.01)
    assert price_usd(p, 0, 0, 0, 0, 1_000_000) == pytest.approx(0.50)


def test_cached_replay_bills_nothing_and_keeps_counts(
    agent_cfg: AgentConfig, tmp_path: Path
) -> None:
    api = FakeAPI([(200, _message(b_commit(3)))])
    inner, meter = _client(agent_cfg, api)
    client = CachedClient(inner, ResponseCache(tmp_path / "c.jsonl"))
    first = client.complete(_request())
    again = CachedClient(inner, ResponseCache(tmp_path / "c.jsonl")).complete(_request())
    assert len(api.bodies) == 1 and meter.calls == 1
    assert first.billed_usd > 0 and again.cached and again.billed_usd == 0.0
    assert again.usage == first.usage and again.served_model == SONNET


# --------------------------------------------------------------------------- thinking


def test_thinking_content_is_never_returned_or_cached(
    agent_cfg: AgentConfig, tmp_path: Path
) -> None:
    usage = {
        "input_tokens": 100,
        "output_tokens": 400,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens_details": {"thinking_tokens": 350},
    }
    api = FakeAPI([(200, _message(b_commit(3), usage=usage, thinking=True))])
    inner, _ = _client(agent_cfg, api)
    cache_path = tmp_path / "c.jsonl"
    r = CachedClient(inner, ResponseCache(cache_path)).complete(_request(thinking="adaptive"))
    assert api.bodies[0]["thinking"] == {"type": "adaptive"}
    assert r.thinking_on and r.usage is not None and r.usage.thinking_tokens == 350
    assert r.text == b_commit(3)
    assert SECRET_THOUGHT not in repr(r)
    assert SECRET_THOUGHT not in cache_path.read_text()


# --------------------------------------------------------------------------- errors


def test_refusal_is_an_invalid_output_with_billed_usage(agent_cfg: AgentConfig) -> None:
    details = {"type": "refusal", "category": None, "explanation": None}
    api = FakeAPI([(200, _message("", stop_reason="refusal", stop_details=details))])
    client, meter = _client(agent_cfg, api)
    with pytest.raises(LLMClientError, match="refusal") as info:
        client.complete(_request())
    assert info.value.response is not None and info.value.response.billed_usd > 0
    assert meter.spent_usd == pytest.approx(info.value.response.billed_usd)


def test_truncated_reply_is_an_invalid_output(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([(200, _message('{"plan":', stop_reason="max_tokens"))])
    client, _ = _client(agent_cfg, api)
    with pytest.raises(LLMClientError, match="max_tokens"):
        client.complete(_request())


@pytest.mark.parametrize("status", [500, 529])  # 429 to the end stops the run (see below)
def test_transient_http_errors_go_to_the_planner_retry(agent_cfg: AgentConfig, status: int) -> None:
    err = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    client, meter = _client(agent_cfg, FakeAPI([(status, err)]))
    with pytest.raises(LLMClientError, match=f"HTTP {status}"):
        client.complete(_request())
    assert meter.calls == 0


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_config_auth_and_permission_errors_stop_the_run(
    agent_cfg: AgentConfig, status: int
) -> None:
    err = {"type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}
    client, _ = _client(agent_cfg, FakeAPI([(status, err)]))
    with pytest.raises(HostedBackendFatalError, match=f"HTTP {status}") as info:
        client.complete(_request())
    assert FAKE_KEY not in str(info.value)


def test_connection_error_on_every_attempt_stops_the_run(agent_cfg: AgentConfig) -> None:
    def broken(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("down", request=request)

    client, _ = _client(agent_cfg, broken)
    with pytest.raises(HostedBackendFatalError, match=r"transport failure.*connection_error"):
        client.complete(_request())


# --------------------------------------------------------------------------- cost cap


def test_cost_cap_stops_before_the_call(agent_cfg: AgentConfig) -> None:
    api = FakeAPI([(200, _message(b_commit(3)))])
    client, meter = _client(agent_cfg, api, cap_usd=0.0001)
    with pytest.raises(CostCapReachedError, match="cost cap"):
        client.complete(_request())
    assert api.bodies == [] and meter.spent_usd == 0.0


def test_worst_case_check_bounds_the_actual_cost(agent_cfg: AgentConfig) -> None:
    """A call whose real cost fits is allowed; the check never under-estimates it."""
    api = FakeAPI([(200, _message(b_commit(3)))])
    client, meter = _client(agent_cfg, api, cap_usd=1.0)
    r = client.complete(_request())
    assert meter.spent_usd == pytest.approx(r.billed_usd)
    assert 0 < meter.spent_usd < 1.0


def test_meter_resumes_from_earlier_spend() -> None:
    meter = CostMeter(cap_usd=1.0, spent_usd=0.99)
    meter.check(0.01)
    with pytest.raises(CostCapReachedError):
        meter.check(0.02)
    with pytest.raises(ValueError):
        CostMeter(cap_usd=0.0)


# --------------------------------------------------------------------------- with the planner


def _hosted_agent(agent: AgentConfig, model: str = SONNET) -> AgentConfig:
    llm = agent.llm.model_copy(update={"backend": "hosted", "model": model})
    return agent.model_copy(update={"llm": llm})


def test_planner_d_decision_through_the_client(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    api = FakeAPI(
        [
            (200, _message(propose(plan(3, n=5), plan(2, n=5), plan(1, n=5)))),
            (200, _message(commit("r3|-|-"))),
        ]
    )
    client, meter = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "D", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    rec = pol.records[0]
    assert rec.source == "llm" and rec.plan_id == "r3|-|-"
    # The conversation breakpoint is off by config (never read back across reply schemas);
    # the static system block always carries one.
    assert not agent.llm.hosted.cache_conversation
    assert all("cache_control" not in b["messages"][-1]["content"][-1] for b in api.bodies)
    assert all(b["system"][0]["cache_control"]["type"] == "ephemeral" for b in api.bodies)
    # Per-step reply limits, thinking off.
    assert [b["max_tokens"] for b in api.bodies] == [1024, 512]
    calls = rec.llm_calls
    assert [c.schema_name for c in calls] == ["ProposePlans", "DChoice"]
    assert all(not c.tokens_estimated and c.cost_usd > 0 for c in calls)
    assert sum(c.cost_usd for c in calls) == pytest.approx(meter.spent_usd)
    assert all(c.served_model == SONNET and c.latency_s is not None for c in calls)


def test_planner_on_opus_uses_the_thinking_token_budget(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg, OPUS)
    api = FakeAPI([(200, _message(b_commit(3), model=OPUS, thinking=True))])
    client, _ = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    call = pol.records[0].llm_calls[0]
    # Thinking counts toward max_tokens, so the adaptive budget is used, not the reply budget.
    assert api.bodies[0]["max_tokens"] == 512 + 2048  # BCommit reply limit + thinking allowance
    assert call.thinking_on and call.served_model == OPUS
    assert SECRET_THOUGHT not in call.model_dump_json()


def test_refusal_retries_then_falls_back_and_accounts_tokens(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    refusal = _message("", stop_reason="refusal")
    api = FakeAPI([(200, refusal), (200, refusal)])
    client, meter = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    rec = pol.records[0]
    assert rec.source == "fallback" and rec.retries == 1
    assert [c.stop_reason for c in rec.llm_calls] == ["refusal", "refusal"]
    assert sum(c.cost_usd for c in rec.llm_calls) == pytest.approx(meter.spent_usd)
    assert meter.spent_usd > 0


def test_cost_cap_is_not_a_planner_fallback(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    api = FakeAPI([])
    client, _ = _client(agent, api, cap_usd=0.0001)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    with pytest.raises(CostCapReachedError):
        pol.decide(first_obs(ep))
    assert pol.records == [] and api.bodies == []


def test_key_never_reaches_records_cache_or_repr(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    tmp_path: Path,
) -> None:
    agent = _hosted_agent(agent_cfg, HAIKU)
    api = FakeAPI([(200, _message(b_commit(3), model=HAIKU, thinking=True))])
    inner, _ = _client(agent, api)
    cache_path = tmp_path / "c.jsonl"
    client = CachedClient(inner, ResponseCache(cache_path))
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    dumped = "".join(r.model_dump_json() for r in pol.records)
    for text in (dumped, cache_path.read_text(), repr(inner), repr(client)):
        assert FAKE_KEY not in text
        assert SECRET_THOUGHT not in text
    assert api.api_keys == [FAKE_KEY]


# --------------------------------------------------------------------------- runaway replies


def test_step_limits_and_thinking_allowance(agent_cfg: AgentConfig) -> None:
    hosted = agent_cfg.llm.hosted
    assert hosted.max_tokens("ProposePlans", "off") == 1024
    assert hosted.max_tokens("DChoice", "off") == 512
    assert hosted.max_tokens("DFinalCommit", "off") == 512
    assert hosted.max_tokens("BCommit", "off") == 512
    assert hosted.max_tokens("ProposePlans", "adaptive") == 3072  # the approved Opus limit
    with pytest.raises(ValueError, match="no max_tokens_by_step entry"):
        hosted.max_tokens("Unknown", "off")


def test_rationale_is_the_last_field_of_every_reply_schema() -> None:
    from agents.schemas import DChoice, DFinalCommit

    for model in (ProposePlans, DChoice, DFinalCommit, BCommit):
        sent = anthropic.transform_schema(json.loads(schema_json(model)))
        assert list(sent["properties"])[-1] == "rationale", model.__name__
        assert "under 300 characters" in sent["properties"]["rationale"]["description"]


def test_cut_off_reply_is_a_runaway_retried_with_a_too_long_note(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    cut = _message('{"plan": {"restriction": 3}, "rationale": "x\\n.\\n.', stop_reason="max_tokens")
    api = FakeAPI([(200, cut), (200, _message(b_commit(3)))])
    client, _ = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    rec = pol.records[0]
    assert rec.source == "llm" and rec.retries == 1
    assert [c.runaway for c in rec.llm_calls] == [True, False]
    assert rec.llm_calls[0].error == "cut off at 512 tokens"
    retry_note = api.bodies[1]["messages"][-1]["content"][0]["text"]
    assert retry_note.startswith("Your reply was too long (cut off at 512 tokens)")


def test_over_long_rationale_is_a_runaway_then_fallback(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    long_reply = json.loads(b_commit(3))
    long_reply["rationale"] = "y" * 301
    bad = _message(json.dumps(long_reply))
    api = FakeAPI([(200, bad), (200, bad)])
    client, _ = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    rec = pol.records[0]
    assert rec.source == "fallback"
    assert [c.runaway for c in rec.llm_calls] == [True, True]
    assert "too long" in api.bodies[1]["messages"][-1]["content"][0]["text"]


def test_other_invalid_replies_are_not_runaways(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    agent = _hosted_agent(agent_cfg)
    api = FakeAPI([(200, _message("not json")), (200, _message(b_commit(3)))])
    client, _ = _client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    calls = pol.records[0].llm_calls
    assert [c.runaway for c in calls] == [False, False] and not calls[0].valid
    assert api.bodies[1]["messages"][-1]["content"][0]["text"].startswith("Your reply was invalid")


# --------------------------------------------------------------------------- attempts (v0.4)

NO_HEADERS: dict[str, str] = {}
_BUSY: dict[str, Any] = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}


Step = Exception | tuple[int, dict[str, Any], dict[str, str]]


class Steps:
    """A fake API scripted per attempt: an exception to raise, or (status, body, headers)."""

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps: list[Step] = list(steps)
        self.n = 0

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.n += 1
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        status, body, headers = step
        return httpx2.Response(
            status, json=body, headers={"request-id": f"req_{self.n}", **headers}
        )


def _retrying_client(
    agent: AgentConfig, api: Handler, cap_usd: float = 5.0, **hosted: Any
) -> tuple[AnthropicClient, CostMeter, list[float]]:
    meter = CostMeter(cap_usd)
    cfg = agent.llm.hosted.model_copy(update={"http_retries": 2, **hosted})
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(api))
    slept: list[float] = []
    client = AnthropicClient(cfg, meter, FAKE_KEY, http_client=http, sleep=slept.append)
    return client, meter, slept


def _timeout(request: httpx2.Request | None = None) -> Exception:
    return httpx2.ReadTimeout("slow")


def test_sdk_retries_are_off_and_the_request_timeout_is_set(agent_cfg: AgentConfig) -> None:
    client, _, _ = _retrying_client(agent_cfg, Steps([]))
    sdk = client._sdk  # pyright: ignore[reportPrivateUsage]
    assert sdk.max_retries == 0
    assert sdk.timeout == agent_cfg.llm.hosted.request_timeout_s == 45.0


def test_timeout_then_success_logs_both_attempts_and_holds_the_worst_case(
    agent_cfg: AgentConfig,
) -> None:
    api = Steps([_timeout(), (200, _message(b_commit(3)), NO_HEADERS)])
    client, meter, slept = _retrying_client(agent_cfg, api, retry_jitter_frac=0.0)
    r = client.complete(_request())
    first, second = r.attempts
    assert (first.outcome, first.retryable, first.status) == ("timeout", True, None)
    assert first.error == "APITimeoutError" and first.wait_s == slept[0] == 0.5
    assert (second.outcome, second.status, second.request_id) == ("ok", 200, "req_2")
    assert r.unconfirmed_usd > 0  # the timed-out attempt may have been billed: worst case kept
    assert meter.unconfirmed_usd == pytest.approx(r.unconfirmed_usd)
    assert meter.spent_usd == pytest.approx(r.billed_usd + r.unconfirmed_usd)
    assert meter.reserved_usd == 0.0 and meter.calls == 1
    assert r.latency_s is not None and r.latency_s >= first.latency_s + second.latency_s


def test_retry_after_header_is_waited_and_logged(agent_cfg: AgentConfig) -> None:
    api = Steps([(429, _BUSY, {"retry-after": "2"}), (200, _message(b_commit(3)), NO_HEADERS)])
    client, meter, slept = _retrying_client(agent_cfg, api)
    r = client.complete(_request())
    assert slept == [2.0]
    assert r.attempts[0].status == 429 and r.attempts[0].retry_after_s == 2.0
    assert r.unconfirmed_usd == 0.0 and meter.unconfirmed_usd == 0.0  # an error is not billed


def test_retry_after_ms_takes_precedence(agent_cfg: AgentConfig) -> None:
    headers = {"retry-after-ms": "1500", "retry-after": "9"}
    api = Steps([(529, _BUSY, headers), (200, _message(b_commit(3)), NO_HEADERS)])
    client, _, slept = _retrying_client(agent_cfg, api)
    client.complete(_request())
    assert slept == [1.5]


def test_exhausted_retries_raise_with_every_attempt(agent_cfg: AgentConfig) -> None:
    api = Steps([(529, _BUSY, NO_HEADERS), (500, _BUSY, NO_HEADERS), (503, _BUSY, NO_HEADERS)])
    client, meter, slept = _retrying_client(agent_cfg, api, retry_jitter_frac=0.0)
    with pytest.raises(LLMClientError, match=r"HTTP 503\) after 3 attempts") as info:
        client.complete(_request())
    assert [a.status for a in info.value.attempts] == [529, 500, 503]
    assert slept == [0.5, 1.0]  # exponential backoff; the last attempt does not wait
    assert [a.wait_s for a in info.value.attempts] == [0.5, 1.0, 0.0]
    assert meter.calls == 0 and meter.spent_usd == 0.0 and meter.reserved_usd == 0.0


def test_backoff_is_capped_and_jittered_within_bounds(agent_cfg: AgentConfig) -> None:
    api = Steps([(500, _BUSY, NO_HEADERS)] * 4)
    client, _, slept = _retrying_client(
        agent_cfg, api, http_retries=3, retry_backoff_initial_s=4.0, retry_backoff_max_s=6.0
    )
    with pytest.raises(LLMClientError):
        client.complete(_request())
    caps = [4.0, 6.0, 6.0]
    assert len(slept) == 3
    assert all(0.75 * c <= w <= c for w, c in zip(slept, caps, strict=True))


def test_long_retry_after_gives_up_instead_of_waiting(agent_cfg: AgentConfig) -> None:
    api = Steps([(503, _BUSY, {"retry-after": "600"})])
    client, _, slept = _retrying_client(agent_cfg, api)
    with pytest.raises(LLMClientError, match=r"after 1 attempt$") as info:
        client.complete(_request())
    assert slept == [] and info.value.attempts[0].retry_after_s == 600.0


# ------------------------------------------------- rate limited to the end: stop the run


def _refused() -> Exception:
    return httpx2.ConnectError("unreachable")


def test_429_on_every_attempt_stops_the_run(agent_cfg: AgentConfig) -> None:
    api = Steps([(429, _BUSY, NO_HEADERS)] * 3 + [(200, _message(b_commit(3)), NO_HEADERS)])
    client, meter, slept = _retrying_client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError, match=r"failed \(HTTP 429\) after 3 attempts"):
        client.complete(_request())
    assert api.n == 3 and len(slept) == 2  # all attempts made, then stop (no 4th call)
    assert meter.spent_usd == 0.0 and meter.unconfirmed_usd == 0.0 and meter.reserved_usd == 0.0


def test_429_with_a_too_long_retry_after_stops_the_run_without_waiting(
    agent_cfg: AgentConfig,
) -> None:
    api = Steps([(429, _BUSY, {"retry-after": "600"})])
    client, _, slept = _retrying_client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError, match=r"failed \(HTTP 429\) after 1 attempt "):
        client.complete(_request())
    assert slept == [] and api.n == 1


def test_network_outage_stops_the_run(agent_cfg: AgentConfig) -> None:
    """The grid-v04 outage pattern: the call in flight times out, then the link is down."""
    api = Steps([_timeout(), _refused(), _refused(), (200, _message(b_commit(3)), NO_HEADERS)])
    client, meter, _ = _retrying_client(agent_cfg, api)
    with pytest.raises(
        HostedBackendFatalError, match=r"failed \(connection_error, timeout\) after 3 attempts"
    ):
        client.complete(_request())
    assert api.n == 3 and meter.reserved_usd == 0.0
    assert meter.unconfirmed_usd > 0  # billing of the timed-out attempt is still unknown


@pytest.mark.parametrize(
    "steps",
    [
        [_refused(), _refused(), _refused()],
        [_timeout(), _timeout(), _timeout()],
        [_timeout(), (429, _BUSY, NO_HEADERS), _refused()],
    ],
    ids=["all-connection", "all-timeout", "mixed-transport"],
)
def test_transport_failure_on_every_attempt_stops_the_run(
    agent_cfg: AgentConfig, steps: list[Step]
) -> None:
    api = Steps(steps)
    client, _, _ = _retrying_client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError, match="transport failure"):
        client.complete(_request())
    assert api.n == 3


@pytest.mark.parametrize(
    "steps",
    [
        [(429, _BUSY, NO_HEADERS)] * 2 + [(200, _message(b_commit(3)), NO_HEADERS)],
        [_timeout(), _refused(), (200, _message(b_commit(3)), NO_HEADERS)],
    ],
    ids=["429-then-ok", "outage-then-ok"],
)
def test_transport_failures_then_success_is_a_normal_call(
    agent_cfg: AgentConfig, steps: list[Step]
) -> None:
    client, _, _ = _retrying_client(agent_cfg, Steps(steps))
    response = client.complete(_request())
    assert [a.outcome for a in response.attempts][-1] == "ok" and len(response.attempts) == 3


def test_a_server_error_among_the_attempts_keeps_the_planner_retry(
    agent_cfg: AgentConfig,
) -> None:
    """Only calls failed purely by transport stop the run; a 5xx keeps the old path."""
    api = Steps([_timeout(), (503, _BUSY, NO_HEADERS), _refused()])
    client, _, _ = _retrying_client(agent_cfg, api)
    with pytest.raises(LLMClientError, match=r"after 3 attempts$"):
        client.complete(_request())


@pytest.mark.parametrize(
    "steps",
    [[(429, _BUSY, NO_HEADERS)] * 3, [_timeout(), _refused(), _refused()]],
    ids=["rate-limited", "outage"],
)
def test_transport_failure_reaches_the_planner_as_a_stop_not_a_fallback(
    agent_cfg: AgentConfig,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    steps: list[Step],
) -> None:
    """Through the real planner: D's first call fails on every attempt. The error propagates
    out of decide() (the harness stops the run); no A+ fallback is recorded."""
    api = Steps(steps)
    agent = _hosted_agent(agent_cfg)
    client, _, _ = _retrying_client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "D", client, agent, world_cfg)
    with pytest.raises(HostedBackendFatalError, match="transport failure"):
        pol.decide(first_obs(ep))
    assert pol.records == [] and api.n == 3


def test_x_should_retry_header_overrides_the_status(agent_cfg: AgentConfig) -> None:
    api = Steps([(500, _BUSY, {"x-should-retry": "false"})])
    client, _, slept = _retrying_client(agent_cfg, api)
    with pytest.raises(LLMClientError, match=r"after 1 attempt$"):
        client.complete(_request())
    assert slept == [] and api.n == 1


def test_fatal_status_is_not_retried(agent_cfg: AgentConfig) -> None:
    err = {"type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}
    api = Steps([(400, err, NO_HEADERS)])
    client, meter, _ = _retrying_client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError):
        client.complete(_request())
    assert api.n == 1 and meter.reserved_usd == 0.0


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


@pytest.mark.parametrize(
    ("status", "body", "headers"),
    [
        # Insufficient credit / billing (documented: 402 billing_error).
        (402, _error("billing_error", "Your credit balance is too low"), NO_HEADERS),
        # A reached org/workspace spend limit (documented: 400 invalid_request_error).
        (400, _error("invalid_request_error", "spend limit reached"), NO_HEADERS),
        # Fatal even if the server says the request may be retried.
        (402, _error("billing_error", "credit"), {"x-should-retry": "true"}),
        (400, _error("invalid_request_error", "limit"), {"x-should-retry": "true"}),
        (401, _error("authentication_error", "bad key"), {"x-should-retry": "true"}),
        (403, _error("permission_error", "denied"), {"x-should-retry": "true"}),
        # A billing error type is fatal at any status, even a normally retried one.
        (429, _error("billing_error", "credit"), NO_HEADERS),
    ],
)
def test_billing_and_credential_errors_stop_at_once_without_retry(
    agent_cfg: AgentConfig, status: int, body: dict[str, Any], headers: dict[str, str]
) -> None:
    api = Steps([(status, body, headers)] + [(200, _message(b_commit(3)), NO_HEADERS)] * 3)
    client, meter, slept = _retrying_client(agent_cfg, api)
    with pytest.raises(HostedBackendFatalError, match=rf"HTTP {status}"):
        client.complete(_request())
    # One attempt, no wait, nothing counted against the cap (an error response is unbilled).
    assert api.n == 1 and slept == []
    assert meter.reserved_usd == 0.0 and meter.spent_usd == 0.0 and meter.unconfirmed_usd == 0.0


def test_plain_rate_limit_is_still_retried(agent_cfg: AgentConfig) -> None:
    api = Steps(
        [
            (429, _error("rate_limit_error", "slow down"), NO_HEADERS),
            (200, _message(b_commit(3)), NO_HEADERS),
        ]
    )
    client, _, slept = _retrying_client(agent_cfg, api)
    response = client.complete(_request())
    assert [a.outcome for a in response.attempts] == ["http_error", "ok"] and len(slept) == 1


def test_every_attempt_reaches_the_decision_record_even_when_all_fail(
    agent_cfg: AgentConfig, world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    """All attempts of the first call fail (a planner retry), the second call works."""
    api = Steps(
        [_timeout(), (503, _BUSY, NO_HEADERS), _timeout(), (200, _message(b_commit(3)), NO_HEADERS)]
        + [(200, _message(b_commit(3)), NO_HEADERS)] * 40
    )
    agent = _hosted_agent(agent_cfg)
    client, _, _ = _retrying_client(agent, api)
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)
    pol = planner(ep, "B", client, agent, world_cfg)
    pol.decide(first_obs(ep))
    failed, ok = pol.records[0].llm_calls
    assert [a.outcome for a in failed.attempts] == ["timeout", "http_error", "timeout"]
    assert failed.latency_s is not None and failed.unconfirmed_usd > 0 and not failed.valid
    assert [a.outcome for a in ok.attempts] == ["ok"] and ok.valid


def test_parallel_reservations_never_cross_the_cap() -> None:
    import threading

    meter = CostMeter(cap_usd=1.0)
    granted: list[float] = []
    lock = threading.Lock()

    def worker() -> None:
        for _ in range(50):
            try:
                held = meter.reserve(0.03)
            except CostCapReachedError:
                return
            with lock:
                granted.append(held)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(granted) <= 1.0 + 1e-12 and len(granted) == 33
    assert meter.reserved_usd == pytest.approx(sum(granted))
