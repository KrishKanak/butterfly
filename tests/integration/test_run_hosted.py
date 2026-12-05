"""The hosted run script end to end on a fake API: the cost cap stops a run cleanly, and a
resume with a higher cap finishes it without paying again for calls already answered."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

import scripts.run_hosted as run_hosted
from agents.anthropic_client import AnthropicClient
from agents.costs import CostMeter
from agents.llm_clients import ChatMessage, HeuristicMock, LLMRequest
from simulation.config import AgentConfig

_SCHEMA = re.compile(r"Reply with one JSON object for schema (\w+)\.")
USAGE = {"input_tokens": 1000, "output_tokens": 50}  # $0.0025 per call at Sonnet 5.5 prices
CALL_USD = (1000 * 2.00 + 50 * 10.00) / 1e6


class MockBackedAPI:
    """Answers each request the way the heuristic mock would, with fixed usage."""

    def __init__(self) -> None:
        self.requests = 0

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests += 1
        body: dict[str, Any] = json.loads(request.content)
        messages = [ChatMessage("system", body["system"][0]["text"])] + [
            ChatMessage(m["role"], m["content"][0]["text"]) for m in body["messages"]
        ]
        match = _SCHEMA.search(messages[-1].content)
        assert match is not None
        req = LLMRequest(tuple(messages), match.group(1), body["model"], 0.0, 1)
        text = HeuristicMock().complete(req).text
        message = {
            "id": "msg",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": USAGE,
        }
        return httpx2.Response(200, json=message, headers={"request-id": "req"})


def _run(
    monkeypatch: pytest.MonkeyPatch,
    api: MockBackedAPI,
    tmp: Path,
    cap: float,
    yes: bool = True,
    models: tuple[str, ...] = ("claude-sonnet-5-5",),
) -> int:
    def fake_client(agent: AgentConfig, meter: CostMeter) -> AnthropicClient:
        http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(api))
        hosted = agent.llm.hosted.model_copy(update={"sdk_max_retries": 0})
        return AnthropicClient(hosted, meter, "sk-fake", http_client=http)

    monkeypatch.setattr(run_hosted, "make_client", fake_client)
    monkeypatch.setattr(run_hosted, "REPO", tmp)  # response cache under tmp, not .cache/
    argv = ["run_hosted", "--run-id", "t", "--models", *models, "--variants", "B"]
    argv += ["--families", "drought", "--out", str(tmp / "out"), "--cost-cap", str(cap)]
    monkeypatch.setattr(sys, "argv", argv + (["--yes"] if yes else []))
    try:
        run_hosted.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_cap_stops_cleanly_and_resume_finishes_without_repaying(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = MockBackedAPI()
    assert _run(monkeypatch, api, tmp_path, cap=1.0, yes=False) == 0
    assert api.requests == 0  # without --yes: estimate only

    code = _run(monkeypatch, api, tmp_path, cap=0.04)
    run_dir = tmp_path / "out" / "t"
    ledger = json.loads((run_dir / "ledger.json").read_text())
    assert code == run_hosted.EXIT_COST_CAP
    assert not (run_dir / "episodes.jsonl").exists()  # the unfinished episode is discarded
    first_session_calls = api.requests
    assert 0 < first_session_calls < 14
    assert ledger["spent_usd"] == pytest.approx(first_session_calls * CALL_USD)

    assert _run(monkeypatch, api, tmp_path, cap=1.0) == 0
    episodes = (run_dir / "episodes.jsonl").read_text().splitlines()
    assert len(episodes) == 1
    ep = json.loads(episodes[0])
    total_calls = ep["llm_calls"]
    # Calls answered before the stop were replayed from the response cache, not re-billed.
    assert api.requests == total_calls
    assert ep["cached_calls"] == first_session_calls
    ledger = json.loads((run_dir / "ledger.json").read_text())
    assert ledger["spent_usd"] == pytest.approx(total_calls * CALL_USD)
    assert len(ledger["sessions"]) == 2
    assert ep["model"] == "claude-sonnet-5-5" and ep["served_models"] == ["claude-sonnet-5-5"]
    assert ep["anthropic_api_version"] and ep["agent_config_hash"] and ep["config_hash"]

    # Already complete: nothing pending, no calls.
    assert _run(monkeypatch, api, tmp_path, cap=1.0) == 0
    assert api.requests == total_calls


def test_several_arms_share_one_cap_and_are_accounted_per_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api = MockBackedAPI()
    arms = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-sonnet-5-5:adaptive")
    assert _run(monkeypatch, api, tmp_path, cap=1.0, yes=False, models=arms) == 0
    out = capsys.readouterr().out
    assert "estimate per arm: claude-haiku-5-5 ~$" in out
    assert "claude-sonnet-5-5:adaptive ~$" in out
    assert api.requests == 0

    assert _run(monkeypatch, api, tmp_path, cap=1.0, models=arms) == 0
    out = capsys.readouterr().out
    assert "PLUMBING CHECK ONLY" in out and "runs away" in out
    run_dir = tmp_path / "out" / "t"
    eps = [json.loads(x) for x in (run_dir / "episodes.jsonl").read_text().splitlines()]
    assert [e["arm"] for e in eps] == list(arms)
    assert [e["thinking"] for e in eps] == ["off", "off", "adaptive"]
    assert all(e["served_models"] == [e["model"]] for e in eps)
    assert all(
        e["runaway_calls"] == 0 and sum(e["calls_by_step"].values()) == e["llm_calls"] for e in eps
    )
    haiku_usd = (1000 * 0.10 + 50 * 0.50) / 1e6
    assert eps[0]["cost_usd"] == pytest.approx(eps[0]["llm_calls"] * haiku_usd)
    assert eps[1]["cost_usd"] == pytest.approx(eps[1]["llm_calls"] * CALL_USD)
    assert eps[2]["cost_usd"] == pytest.approx(eps[2]["llm_calls"] * CALL_USD)
    # The adaptive arm's requests were not answered from the thinking-off arm's cache.
    assert eps[2]["cached_calls"] == 0
    ledger = json.loads((run_dir / "ledger.json").read_text())
    assert ledger["models"] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    by_model = ledger["spent_by_model_usd"]
    assert by_model["claude-haiku-5-5"] == pytest.approx(eps[0]["cost_usd"])
    assert by_model["claude-sonnet-5-5"] == pytest.approx(eps[1]["cost_usd"] + eps[2]["cost_usd"])
    assert ledger["spent_usd"] == pytest.approx(sum(by_model.values()))


def test_bad_arm_spec_is_refused() -> None:
    assert run_hosted.parse_arm("claude-opus-5-5") == ("claude-opus-5-5", "claude-opus-5-5", None)
    with pytest.raises(SystemExit, match="off or adaptive"):
        run_hosted.parse_arm("claude-opus-5-5:maybe")


def test_test_seeds_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = ["run_hosted", "--run-id", "t", "--model", "claude-sonnet-5-5", "--seeds", "1000"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="development seeds"):
        run_hosted.main()
