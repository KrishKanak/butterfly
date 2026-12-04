"""LLM client interface, mock backends and the response cache (SPEC.md §8.4).

Phase 3a ships only mock backends; tests never touch a network. The interface is the
OpenAI-compatible chat shape so a free local server (Phase 3b) can implement it.

Every response is cached by (prompt hash, model, params): the prompt hash covers the
messages and the requested output schema; params are temperature and max_tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant"]
CHARS_PER_TOKEN = 4  # rough estimate used only when a backend reports no token counts


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    messages: tuple[ChatMessage, ...]
    schema_name: str  # name of the output model the planner expects
    model: str
    temperature: float
    max_tokens: int

    def prompt_hash(self) -> str:
        payload = {
            "messages": [[m.role, m.content] for m in self.messages],
            "schema": self.schema_name,
        }
        return _sha(payload)

    def params(self) -> dict[str, Any]:
        return {"temperature": self.temperature, "max_tokens": self.max_tokens}

    def cache_key(self) -> str:
        return _sha({"prompt": self.prompt_hash(), "model": self.model, "params": self.params()})


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    cached: bool = False


class LLMClientError(RuntimeError):
    """A backend failure the planner treats like an invalid output (retry, then fallback)."""


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


def _sha(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _estimated(request: LLMRequest, text: str) -> LLMResponse:
    prompt = sum(estimate_tokens(m.content) for m in request.messages)
    return LLMResponse(text, prompt, estimate_tokens(text), tokens_estimated=True)


# --------------------------------------------------------------------------- cache


class ResponseCache:
    """Responses keyed by ``LLMRequest.cache_key``; optionally persisted as JSON lines."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, key: str, request: LLMRequest, response: LLMResponse) -> None:
        entry = {
            "key": key,
            "prompt_hash": request.prompt_hash(),
            "model": request.model,
            "params": request.params(),
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "tokens_estimated": response.tokens_estimated,
        }
        self._entries[key] = entry
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def __len__(self) -> int:
        return len(self._entries)


class CachedClient:
    """Wraps a client: serves repeated requests from the cache, stores new responses."""

    def __init__(self, inner: LLMClient, cache: ResponseCache) -> None:
        self.inner = inner
        self.cache = cache

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request.cache_key()
        hit = self.cache.get(key)
        if hit is not None:
            return LLMResponse(
                hit["text"],
                hit["prompt_tokens"],
                hit["completion_tokens"],
                hit["tokens_estimated"],
                cached=True,
            )
        response = self.inner.complete(request)
        self.cache.put(key, request, response)
        return response


# --------------------------------------------------------------------------- mocks


class ScriptExhaustedError(AssertionError):
    """The planner asked a scripted mock for more responses than the test provided."""


@dataclass
class ScriptedMock:
    """Returns canned responses in order; records every request. For tests."""

    responses: Sequence[str | Callable[[LLMRequest], str]]
    requests: list[LLMRequest] = field(default_factory=lambda: [])

    def complete(self, request: LLMRequest) -> LLMResponse:
        if len(self.requests) >= len(self.responses):
            raise ScriptExhaustedError(f"script has {len(self.responses)} responses")
        item = self.responses[len(self.requests)]
        self.requests.append(request)
        text = item(request) if callable(item) else item
        return _estimated(request, text)


_SECTION = re.compile(r"^## (\w+)\n```json\n(.*?)\n```", re.MULTILINE | re.DOTALL)


def prompt_sections(messages: Sequence[ChatMessage]) -> dict[str, Any]:
    """The latest JSON tool output of each name in the conversation (``## name`` blocks)."""
    out: dict[str, Any] = {}
    for m in messages:
        for name, body in _SECTION.findall(m.content):
            out[name] = json.loads(body)
    return out


@dataclass
class HeuristicMock:
    """A deterministic stand-in for an LLM that reads only the prompt text.

    D: propose restriction levels 3, 2, 1 and (if one is feasible) level 3 with a repair
    (the emergency repair first), ``screen_samples`` samples each; after comparing, revise
    once to give the two best plans the full sample count; then commit the best-ranked plan.
    B: emergency repair if a failure is active and it is feasible, else a restriction level
    set by storage.
    """

    screen_samples: int = 5
    requests: list[LLMRequest] = field(default_factory=lambda: [])

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        sec = prompt_sections(request.messages)
        handler = {
            "ProposePlans": self._propose,
            "DChoice": self._choose,
            "DFinalCommit": self._final,
            "BCommit": self._b_commit,
        }[request.schema_name]
        return _estimated(request, json.dumps(handler(sec)))

    def _propose(self, sec: dict[str, Any]) -> dict[str, Any]:
        actions = sec["list_actions"]
        n = min(self.screen_samples, actions["n_samples_max"])
        plans: list[dict[str, Any]] = [
            {"restriction": lv, "repair": None, "import_option": None, "n_samples": n}
            for lv in (3, 2, 1)
        ]
        repair = _preferred_repair(actions)
        if repair is not None:
            plans.append(
                {"restriction": 3, "repair": repair, "import_option": None, "n_samples": n}
            )
        return {"plans": plans, "rationale": "Screen restriction levels and one repair."}

    def _choose(self, sec: dict[str, Any]) -> dict[str, Any]:
        rows = sec["compare_plans"]["rows"]
        n_max = sec["list_actions"]["n_samples_max"]
        best = rows[0]
        if best["n"] < n_max:
            top = [r["plan_id"] for r in rows[:2]]
            return {
                "action": "revise",
                "plans": [_spec_from_id(pid, sec, n_max) for pid in top],
                "rationale": "Confirm the two best plans on all samples.",
            }
        return _commit(rows, "commit")

    def _final(self, sec: dict[str, Any]) -> dict[str, Any]:
        out = _commit(sec["compare_plans"]["rows"], None)
        return out

    def _b_commit(self, sec: dict[str, Any]) -> dict[str, Any]:
        obs, actions = sec["observe_world"], sec["list_actions"]
        storage = obs["storage_pct_of_capacity"]
        level = 3 if storage < 40 else 2 if storage < 60 else 1
        repair = None
        if obs["network_failure_active"]:
            repair = _emergency_repair(actions)
            level = 3
        return {
            "plan": {"restriction": level, "repair": repair, "import_option": None},
            "rationale": f"Storage is {storage:.0f}% of capacity.",
        }


def _emergency_repair(actions: dict[str, Any]) -> str | None:
    """The feasible repair that reverses a network failure (published reduction is null)."""
    return next(
        (
            r["id"]
            for r in actions["repairs"]
            if r["feasible_now"] and r["leakage_reduction_pct_points"] is None
        ),
        None,
    )


def _preferred_repair(actions: dict[str, Any]) -> str | None:
    """The emergency repair if feasible, else the first feasible repair."""
    first = next((r["id"] for r in actions["repairs"] if r["feasible_now"]), None)
    return _emergency_repair(actions) or first


def _commit(rows: list[dict[str, Any]], action: str | None) -> dict[str, Any]:
    best = rows[0]
    out: dict[str, Any] = {
        "plan_id": best["plan_id"],
        "rationale": (
            f"Lowest mean score on shared samples ({best['mean_shared']:.3f}) among compared plans."
        ),
        "evidence": [r["plan_id"] for r in rows[:2]],
    }
    if action is not None:
        out = {"action": action, **out}
    return out


def _spec_from_id(plan_id: str, sec: dict[str, Any], n_samples: int) -> dict[str, Any]:
    level, repair, imp = plan_id.split("|")
    option = None
    if imp != "-":
        option = next(
            o["index"]
            for o in sec["list_actions"]["import_options"]
            if f"{o['volume_ml']:g}ml/{o['days']}d" == imp
        )
    return {
        "restriction": int(level[1:]),
        "repair": None if repair == "-" else repair,
        "import_option": option,
        "n_samples": n_samples,
    }
