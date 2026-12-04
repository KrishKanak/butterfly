"""Mock clients and the response cache (keyed by prompt hash, model and params)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.llm_clients import (
    CachedClient,
    ChatMessage,
    LLMRequest,
    ResponseCache,
    ScriptedMock,
    ScriptExhaustedError,
    prompt_sections,
)


def _req(content: str = "hi", model: str = "m", temperature: float = 0.0) -> LLMRequest:
    return LLMRequest((ChatMessage("user", content),), "BCommit", model, temperature, 64)


def test_cache_key_depends_on_prompt_model_and_params() -> None:
    base = _req()
    assert base.cache_key() == _req().cache_key()
    assert base.cache_key() != _req(content="other").cache_key()
    assert base.cache_key() != _req(model="other").cache_key()
    assert base.cache_key() != _req(temperature=0.5).cache_key()
    assert base.prompt_hash() == _req(model="other").prompt_hash()


def test_cached_client_hits_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    inner = ScriptedMock(["first"])
    client = CachedClient(inner, ResponseCache(path))
    a = client.complete(_req())
    b = client.complete(_req())
    assert (a.text, a.cached, b.text, b.cached) == ("first", False, "first", True)
    assert len(inner.requests) == 1
    reloaded = CachedClient(ScriptedMock([]), ResponseCache(path))
    assert reloaded.complete(_req()).text == "first"  # served from disk, no inner call


def test_scripted_mock_refuses_extra_calls() -> None:
    mock = ScriptedMock(["one"])
    mock.complete(_req())
    with pytest.raises(ScriptExhaustedError):
        mock.complete(_req())


def test_token_counts_are_marked_as_estimates() -> None:
    r = ScriptedMock(["x" * 40]).complete(_req("y" * 8))
    assert (r.prompt_tokens, r.completion_tokens, r.tokens_estimated) == (2, 10, True)


def test_prompt_sections_keep_the_latest_block() -> None:
    msgs = (
        ChatMessage("user", '## a\n```json\n{"v": 1}\n```'),
        ChatMessage("user", '## a\n```json\n{"v": 2}\n```\n\n## b\n```json\n[]\n```'),
    )
    assert prompt_sections(msgs) == {"a": {"v": 2}, "b": []}
