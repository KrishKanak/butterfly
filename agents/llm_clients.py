"""LLM client interface, mock backends and the response cache (SPEC.md v0.3.2 §8.4).

Backends: the deterministic mocks here (tests, smoke runs) and the Anthropic API client in
``agents.anthropic_client``. Tests never touch a network.

Every response is cached by (prompt hash, model, params): the prompt hash covers the
messages, the output schema name and its JSON schema; params are temperature, max_tokens,
effort and thinking mode.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from agents.prompts import RETRY, expand

Role = Literal["system", "user", "assistant"]
CHARS_PER_TOKEN = 4  # rough estimate used only when a backend reports no token counts


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


ThinkingMode = Literal["off", "adaptive"]


@dataclass(frozen=True, slots=True)
class LLMRequest:
    messages: tuple[ChatMessage, ...]
    schema_name: str  # name of the output model the planner expects
    model: str
    temperature: float  # used by the mock only; hosted models reject sampling params
    max_tokens: int
    # JSON schema of the output model (canonical JSON). Hosted backends enforce it with
    # structured outputs; the planner validates every reply with the Pydantic model anyway.
    output_schema: str = ""
    effort: str | None = None  # hosted only: low | medium | high | xhigh | max
    thinking: ThinkingMode | None = None  # hosted only
    # Hosted only: also cache the conversation so far, because the planner will make another
    # call in this decision that extends it (D's propose and choose steps).
    cache_conversation: bool = False

    def prompt_hash(self) -> str:
        payload = {
            "messages": [[m.role, m.content] for m in self.messages],
            "schema": self.schema_name,
            "output_schema": self.output_schema,
        }
        return _sha(payload)

    def params(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "effort": self.effort,
            "thinking": self.thinking,
        }

    def cache_key(self) -> str:
        return _sha({"prompt": self.prompt_hash(), "model": self.model, "params": self.params()})


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Real token counts reported by a hosted backend, and the cost they were billed."""

    input_tokens: int  # uncached prompt tokens
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int  # includes thinking tokens
    thinking_tokens: int
    cost_usd: float

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens


AttemptOutcome = Literal["ok", "timeout", "connection_error", "http_error"]


@dataclass(frozen=True, slots=True)
class Attempt:
    """One HTTP attempt of a hosted call (SPEC v0.4 §8.4): every attempt is logged, including
    the ones the client retried. Times in seconds from the call's start."""

    index: int  # 0 = first attempt
    outcome: AttemptOutcome
    started_s: float
    latency_s: float
    status: int | None = None  # HTTP status, when the server answered
    request_id: str | None = None
    retryable: bool = False
    retry_after_s: float | None = None  # the server's retry-after, if it sent one
    wait_s: float = 0.0  # waited after this attempt before the next one
    error: str | None = None  # exception class name; never a message body


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    cached: bool = False
    usage: TokenUsage | None = None  # hosted backends only
    served_model: str | None = None  # model id the backend reports having used
    stop_reason: str | None = None
    thinking_on: bool = False
    latency_s: float | None = None  # wall time of the backend call (None if served from cache)
    request_id: str | None = None
    attempts: tuple[Attempt, ...] = ()  # hosted only; empty when served from the cache
    # $ counted against the cap for attempts whose billing is unknown (timeouts, dropped
    # connections: the server may have produced output); hosted only.
    unconfirmed_usd: float = 0.0

    @property
    def billed_usd(self) -> float:
        """Cost charged by this call (0 when served from the response cache)."""
        return 0.0 if self.cached or self.usage is None else self.usage.cost_usd


class LLMClientError(RuntimeError):
    """A backend failure the planner treats like an invalid output (retry, then fallback).

    ``response`` carries the token usage when the call was billed but its reply is unusable
    (a refusal or a truncated reply), so the decision record still accounts for the tokens.
    """

    def __init__(
        self,
        message: str,
        response: LLMResponse | None = None,
        attempts: tuple[Attempt, ...] = (),
        unconfirmed_usd: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.response = response
        # The attempts made (when no response carries them: every attempt failed).
        self.attempts = response.attempts if response is not None else attempts
        self.unconfirmed_usd = response.unconfirmed_usd if response is not None else unconfirmed_usd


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
        self._lock = threading.Lock()  # episodes run in parallel threads (SPEC v0.4 §9.5)
        self._entries: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, request: LLMRequest, response: LLMResponse) -> None:
        """Store a response. Only the reply text and counts are kept: no prompt text, no
        thinking content (hosted clients never return it), no request headers."""
        entry: dict[str, Any] = {
            "key": key,
            "prompt_hash": request.prompt_hash(),
            "model": request.model,
            "params": request.params(),
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "tokens_estimated": response.tokens_estimated,
            "usage": None if response.usage is None else asdict(response.usage),
            "served_model": response.served_model,
            "stop_reason": response.stop_reason,
            "thinking_on": response.thinking_on,
        }
        line = json.dumps(entry, sort_keys=True) + "\n"
        with self._lock:
            self._entries[key] = entry
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a") as fh:
                    fh.write(line)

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
            usage = hit.get("usage")
            return LLMResponse(
                hit["text"],
                hit["prompt_tokens"],
                hit["completion_tokens"],
                hit["tokens_estimated"],
                cached=True,
                usage=None if usage is None else TokenUsage(**usage),
                served_model=hit.get("served_model"),
                stop_reason=hit.get("stop_reason"),
                thinking_on=bool(hit.get("thinking_on", False)),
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
    """The latest JSON tool output of each name in the conversation (``## name`` blocks),
    with column tables expanded back into lists of records."""
    out: dict[str, Any] = {}
    for m in messages:
        for name, body in _SECTION.findall(m.content):
            out[name] = expand(json.loads(body))
    return out


_SCREEN_PLANS = 4  # restriction 3, 2, 1 and one repair (the mock's screen; at most)


def _screen_n(screen_samples: int, actions: dict[str, Any]) -> int:
    """Samples per screened plan: ``screen_samples``, fewer when the decision's rollout
    budget cannot pay for the screen plus the baseline (budget sweep, SPEC §9.4)."""
    per_plan = actions["rollout_budget_remaining"] // (_SCREEN_PLANS + 1)
    return max(1, min(screen_samples, actions["n_samples_max"], per_plan))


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
        n = _screen_n(self.screen_samples, actions)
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
        actions = sec["list_actions"]
        n_max = actions["n_samples_max"]
        best = rows[0]
        # Revise (two best plans on all samples) only if the decision's budget allows it.
        n = _screen_n(self.screen_samples, actions)
        revision = 2 * (n_max - n)
        affordable = actions["rollout_budget_remaining"] >= _SCREEN_PLANS * n + n + revision
        if best["n"] < n_max and affordable:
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


INJECTED_FAULT = "not json (injected fault)"


@dataclass
class FaultInjectingMock:
    """``HeuristicMock`` with deterministic invalid replies, so the site's fallback and retry
    displays are exercised in CI (never used for results).

    At the first stage of a decision (``ProposePlans`` for D, ``BCommit`` for B): on a day in
    ``fallback_days`` every reply is invalid, so the planner falls back to A+; on a day in
    ``retry_days`` only the first reply is invalid, so one retry succeeds. Stateless (the day
    and whether a request is a retry come from the prompt), so a replay reproduces it exactly.
    """

    fallback_days: frozenset[int] = frozenset({14})  # CI fixture choice, not a tunable
    retry_days: frozenset[int] = frozenset({28})  # CI fixture choice, not a tunable
    inner: HeuristicMock = field(default_factory=HeuristicMock)

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.schema_name in ("ProposePlans", "BCommit"):
            day = prompt_sections(request.messages)["observe_world"]["day"]
            is_retry = request.messages[-1].content.startswith(RETRY.split("{", 1)[0])
            if day in self.fallback_days or (day in self.retry_days and not is_retry):
                return _estimated(request, INJECTED_FAULT)
        return self.inner.complete(request)
