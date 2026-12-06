"""Hosted LLM backend: Claude through the official Anthropic Python SDK (SPEC.md v0.3.2 §8.4).

Request shape, per call:

- **Structured outputs** (``output_config.format`` with the output model's JSON schema) make
  every reply schema-valid JSON. Forced tool use is not available on Claude Sonnet 5.5.
  Constraints the API cannot express are removed by the SDK's ``transform_schema`` and still
  checked by the planner's Pydantic validation.
- **No sampling parameters.** Claude Sonnet 5.5 and Haiku 5.5 reject a non-default
  temperature, so none is sent; replay relies on the response cache, not determinism.
- **Thinking** is off by default: Sonnet 5.5 turns it off with ``between_tools`` and Haiku 5.5
  with ``disabled`` (per-model config). Opus 5.5 cannot turn it off, so it always runs
  adaptive thinking (effort is the control). When thinking is on, only the fact and the
  thinking token count are recorded; thinking blocks are never read, stored, logged or shown,
  and never sent back: earlier assistant turns are replayed as text only, which the API's
  history check allows (removing all thinking blocks keeps a conversation valid).
- **Prompt caching:** one breakpoint on the static system block (instructions, units, field
  glossary, output schemas) and, when the planner will extend the conversation in the same
  decision, one on the latest message.
- **No refusal fallback model.** Switching models mid-experiment would contaminate the model
  comparison; a refusal is an invalid output (one retry, then the A+ fallback), recorded.

Attempts (v0.4): the SDK's automatic retries are off (``max_retries=0``). The client makes
each attempt itself, with the SDK's retry policy - retry on timeouts, connection errors and
HTTP 408/409/429/5xx unless the server sends ``x-should-retry: false`` (or when it sends
``true``); wait the server's ``retry-after-ms``/``retry-after`` if given (giving up when it
exceeds ``retry_after_max_s``), else exponential backoff with jitter - and records every
attempt (outcome, status, latency, request id, retry-after, wait) in the response. Each
attempt reserves its worst-case cost against the cap first; an attempt whose billing is
unknown (timeout, dropped connection) keeps that worst case as unconfirmed spend.

Errors: transient failures (rate limits, overload, 5xx, timeouts, connection errors) that
survive the retries become ``LLMClientError`` (the planner's retry/fallback path,
SPEC §8.2). Configuration, authentication, permission and billing errors raise
``HostedBackendFatalError`` and stop the run: falling back to A+ on every call would silently
corrupt the results. HTTP 400 (also a reached spend limit), 401, 402 (insufficient credit) and
403, and any ``billing_error``/``authentication_error``/``permission_error`` body, are fatal on
the first attempt even if the server sends ``x-should-retry: true``. A call whose every attempt
was a transport failure - HTTP 429 (including giving up on a too-long ``retry-after``), a
timeout or a lost connection, in any mix - also stops the run. Only calls with at least one
5xx/408/409 among their failed attempts still reach the planner's retry and A+ fallback.
"""

from __future__ import annotations

import dataclasses
import email.utils
import json
import threading
import time
from collections.abc import Callable
from typing import Any, cast

import anthropic
import httpx2
import numpy as np
from anthropic.types import Message, MessageParam, TextBlockParam

from agents.costs import CostMeter, price_usd, worst_case_usd
from agents.llm_clients import (
    Attempt,
    AttemptOutcome,
    LLMClientError,
    LLMRequest,
    LLMResponse,
    TokenUsage,
)
from simulation.config import HostedConfig, HostedModelConfig

# HTTP statuses worth the planner's retry (after the SDK's own retries); others are fatal.
_TRANSIENT_STATUS = frozenset({408, 409, 429})
# Always fatal, whatever ``x-should-retry`` says: bad request or a reached spend limit (400),
# authentication (401), billing / insufficient credit (402), permission (403). Retrying these
# would turn every call into an A+ fallback and silently corrupt the run.
_FATAL_STATUS = frozenset({400, 401, 402, 403})
# A call whose every attempt was a transport failure - this status, a timeout or a lost
# connection, in any mix - stops the run instead of falling back to A+.
_RATE_LIMITED = 429
# Always fatal at any status (e.g. a billing error sent with 429).
_FATAL_ERROR_TYPES = frozenset({"billing_error", "authentication_error", "permission_error"})


class HostedBackendFatalError(RuntimeError):
    """A backend error that must stop the run (bad config, auth, permissions, billing)."""


class AnthropicClient:
    """``LLMClient`` for the Anthropic Messages API. Wrap in ``CachedClient`` for replay."""

    def __init__(
        self,
        hosted: HostedConfig,
        meter: CostMeter,
        api_key: str,
        http_client: anthropic.DefaultHttpxClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._hosted = hosted
        self._meter = meter
        self._sleep = sleep
        self._jitter = np.random.default_rng(hosted.retry_jitter_seed)
        self._jitter_lock = threading.Lock()  # one client serves parallel episodes
        # The key goes straight into the SDK client and is not kept on this object. The SDK's
        # own retries are off: every attempt is made and logged here.
        self._sdk = anthropic.Anthropic(
            api_key=api_key,
            timeout=hosted.request_timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return f"AnthropicClient(models={sorted(self._hosted.models)})"

    @property
    def meter(self) -> CostMeter:
        return self._meter

    def model_config(self, model: str) -> HostedModelConfig:
        try:
            return self._hosted.models[model]
        except KeyError:
            known = ", ".join(sorted(self._hosted.models))
            raise HostedBackendFatalError(
                f"model {model!r} has no price table in agent.yaml (known: {known})"
            ) from None

    def request_params(self, request: LLMRequest) -> dict[str, Any]:
        """The Messages API parameters for ``request`` (exposed for tests and the probe)."""
        cfg = self.model_config(request.model)
        thinking = self._hosted.effective_thinking(request.model, request.thinking)
        effort = request.effort or self._hosted.effort
        system, turns = _split(request)
        cache: dict[str, str] = {"type": "ephemeral", "ttl": self._hosted.cache_ttl}
        system_blocks: list[TextBlockParam] = [
            {"type": "text", "text": system, "cache_control": cache}  # type: ignore[typeddict-item]
        ]
        messages: list[MessageParam] = [
            {"role": role, "content": [{"type": "text", "text": text}]} for role, text in turns
        ]
        if request.cache_conversation and messages:
            last = cast(list[dict[str, Any]], messages[-1]["content"])
            last[-1]["cache_control"] = cache
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": system_blocks,
            "messages": messages,
            "thinking": (
                {"type": "adaptive"}
                if thinking == "adaptive" or cfg.thinking_off is None
                else {"type": cfg.thinking_off}
            ),
            "output_config": {"effort": effort},
        }
        if request.output_schema:
            schema = anthropic.transform_schema(json.loads(request.output_schema))
            params["output_config"]["format"] = {"type": "json_schema", "schema": schema}
        return params

    def complete(self, request: LLMRequest) -> LLMResponse:
        cfg = self.model_config(request.model)
        params = self.request_params(request)
        prompt_chars = sum(len(m.content) for m in request.messages) + len(request.output_schema)
        worst = worst_case_usd(
            cfg, prompt_chars, request.max_tokens, self._hosted.worst_case_chars_per_token
        )
        n_attempts = 1 + self._hosted.http_retries
        attempts: list[Attempt] = []
        unconfirmed = 0.0
        call_start = time.perf_counter()
        for index in range(n_attempts):
            held = self._meter.reserve(worst)  # CostCapReachedError stops the run here
            settled = False
            started = time.perf_counter()
            try:
                message = cast(Message, self._sdk.messages.create(**params))
            except anthropic.APIConnectionError as exc:  # includes APITimeoutError
                unconfirmed += self._meter.settle(held, request.model, None, call=False)
                settled = True
                timeout = isinstance(exc, anthropic.APITimeoutError)
                outcome: AttemptOutcome = "timeout" if timeout else "connection_error"
                failure = f"{outcome.replace('_', ' ')} ({type(exc).__name__})"
                status, request_id, retry_after = None, None, None
                retryable, error = True, type(exc).__name__
            except anthropic.APIStatusError as exc:
                self._meter.settle(held, request.model, 0.0, call=False)
                settled = True
                status, request_id = exc.status_code, exc.request_id
                retryable = _should_retry(exc.response)
                if _always_fatal(exc) or (not retryable and not _transient(status)):
                    raise HostedBackendFatalError(
                        f"API error {type(exc).__name__} (HTTP {status}, request "
                        f"{request_id}): {exc.message}"
                    ) from exc
                outcome, error = "http_error", type(exc).__name__
                failure = f"API error {type(exc).__name__} (HTTP {status})"
                retry_after = _retry_after_s(exc.response.headers)
            else:
                latency = time.perf_counter() - started
                attempts.append(
                    Attempt(
                        index,
                        "ok",
                        started - call_start,
                        latency,
                        status=200,
                        request_id=message._request_id,  # pyright: ignore[reportPrivateUsage]
                    )
                )
                response = self._response(request, cfg, message, latency, params)
                self._meter.settle(held, request.model, response.billed_usd, call=True)
                settled = True
                response = dataclasses.replace(
                    response,
                    latency_s=time.perf_counter() - call_start,  # all attempts and waits
                    attempts=tuple(attempts),
                    unconfirmed_usd=unconfirmed,
                )
                return self._checked(message, response)
            finally:
                if not settled:  # an unexpected exception: billing unknown
                    self._meter.settle(held, request.model, None, call=False)
            latency = time.perf_counter() - started
            wait = self._wait_s(index, retryable, retry_after, n_attempts)
            attempts.append(
                Attempt(
                    index,
                    outcome,
                    started - call_start,
                    latency,
                    status=status,
                    request_id=request_id,
                    retryable=retryable,
                    retry_after_s=retry_after,
                    wait_s=wait or 0.0,
                    error=error,
                )
            )
            if wait is None:
                tried = f"after {len(attempts)} attempt{'s' * (len(attempts) > 1)}"
                if all(_transport_failure(a) for a in attempts):
                    # Rate limited or unreachable to the end: stop (resumable) rather than
                    # fall back to A+, which would put transport-caused decisions into D.
                    kinds = ", ".join(sorted({_failure_kind(a) for a in attempts}))
                    raise HostedBackendFatalError(
                        f"transport failure: every attempt failed ({kinds}) {tried} "
                        f"(last request {request_id}); rerun the same command to resume"
                    )
                raise LLMClientError(
                    f"{failure} {tried}", attempts=tuple(attempts), unconfirmed_usd=unconfirmed
                )
            self._sleep(wait)
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _wait_s(
        self, index: int, retryable: bool, retry_after: float | None, n_attempts: int
    ) -> float | None:
        """Seconds to wait before the next attempt, or None to give up."""
        h = self._hosted
        if not retryable or index + 1 >= n_attempts:
            return None
        if retry_after is not None and retry_after > 0:
            return retry_after if retry_after <= h.retry_after_max_s else None
        backoff = min(h.retry_backoff_initial_s * 2.0**index, h.retry_backoff_max_s)
        with self._jitter_lock:
            u = float(self._jitter.random())
        return backoff * (1.0 - h.retry_jitter_frac * u)

    def _checked(self, message: Message, response: LLMResponse) -> LLMResponse:
        """A billed reply that cannot be used is an invalid output (with its usage)."""
        if message.stop_reason == "refusal":
            details = message.stop_details
            category = details.category if details is not None else None
            raise LLMClientError(f"model declined the request (refusal: {category})", response)
        if message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
            raise LLMClientError(f"reply cut off ({message.stop_reason})", response)
        if message.stop_reason != "end_turn":
            raise LLMClientError(f"unexpected stop reason {message.stop_reason}", response)
        return response

    def _response(
        self,
        request: LLMRequest,
        cfg: HostedModelConfig,
        message: Message,
        latency_s: float,
        params: dict[str, Any],
    ) -> LLMResponse:
        u = message.usage
        writes = u.cache_creation_input_tokens or 0
        if u.cache_creation is not None:
            write_5m = u.cache_creation.ephemeral_5m_input_tokens
            write_1h = u.cache_creation.ephemeral_1h_input_tokens
        elif self._hosted.cache_ttl == "1h":
            write_5m, write_1h = 0, writes
        else:
            write_5m, write_1h = writes, 0
        reads = u.cache_read_input_tokens or 0
        thinking_tokens = (
            u.output_tokens_details.thinking_tokens if u.output_tokens_details is not None else 0
        )
        prompt_tokens = u.input_tokens + writes + reads
        if prompt_tokens > cfg.max_prompt_tokens:
            raise HostedBackendFatalError(
                f"prompt of {prompt_tokens} tokens exceeds the priced range "
                f"({cfg.max_prompt_tokens}) of {request.model}"
            )
        cost = price_usd(
            cfg.prices_usd_per_mtok, u.input_tokens, write_5m, write_1h, reads, u.output_tokens
        )
        usage = TokenUsage(
            input_tokens=u.input_tokens,
            cache_write_tokens=writes,
            cache_read_tokens=reads,
            output_tokens=u.output_tokens,
            thinking_tokens=thinking_tokens,
            cost_usd=cost,
        )
        # Only text blocks are read. Thinking blocks are skipped unread (never stored).
        text = "".join(b.text for b in message.content if b.type == "text")
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=u.output_tokens,
            tokens_estimated=False,
            usage=usage,
            served_model=message.model,
            stop_reason=message.stop_reason,
            thinking_on=params["thinking"]["type"] == "adaptive",
            latency_s=latency_s,
            request_id=message._request_id,  # pyright: ignore[reportPrivateUsage]  # public SDK field
        )


def _transient(status: int) -> bool:
    return status in _TRANSIENT_STATUS or status >= 500


def _transport_failure(attempt: Attempt) -> bool:
    """A failure of the link, not of the request: timeout, lost connection or HTTP 429."""
    return attempt.outcome in ("timeout", "connection_error") or attempt.status == _RATE_LIMITED


def _failure_kind(attempt: Attempt) -> str:
    return f"HTTP {attempt.status}" if attempt.status is not None else attempt.outcome


def _always_fatal(exc: anthropic.APIStatusError) -> bool:
    """Config, auth, permission and billing errors stop the run even if the server says the
    request may be retried: the run must stop and resume later, not fall back to A+."""
    if exc.status_code in _FATAL_STATUS:
        return True
    body: object = exc.body
    error = cast(dict[str, object], body).get("error") if isinstance(body, dict) else None
    kind = cast(dict[str, object], error).get("type") if isinstance(error, dict) else None
    return kind in _FATAL_ERROR_TYPES


def _should_retry(response: httpx2.Response) -> bool:
    """The SDK's retry rule: the server's ``x-should-retry`` header, else the status."""
    header = response.headers.get("x-should-retry")
    if header == "true":
        return True
    if header == "false":
        return False
    return _transient(response.status_code)


def _retry_after_s(headers: httpx2.Headers) -> float | None:
    """The server's retry-after in seconds (``retry-after-ms``, then ``retry-after`` as
    seconds or an HTTP date), as the SDK reads it; None if absent or unreadable."""
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return float(value) / scale
        except ValueError:
            pass
    date = headers.get("retry-after")
    parsed = email.utils.parsedate_tz(date) if date else None
    if parsed is None:
        return None
    return float(email.utils.mktime_tz(parsed) - time.time())


def _split(request: LLMRequest) -> tuple[str, list[tuple[Any, str]]]:
    """The system text and the user/assistant turns (the API takes system separately)."""
    if not request.messages or request.messages[0].role != "system":
        raise ValueError("a hosted request starts with one system message")
    turns = [(m.role, m.content) for m in request.messages[1:]]
    if any(role == "system" for role, _ in turns):
        raise ValueError("only the first message may be a system message")
    return request.messages[0].content, turns
