"""OpenTelemetry tracing (SPEC.md §8.5): one trace per decision, a span per LLM and tool call.

Instrumented code (``agents/planner.py``, ``agents/tools.py``, ``mcp_server/session.py``)
uses only the OpenTelemetry API through this module, so it costs next to nothing and changes
nothing until ``configure`` installs an SDK provider (``opentelemetry-sdk``, the
``telemetry`` extra). Tracing never touches a random stream, so seeded replay is unaffected.

Trace layout (span names and ``gen_ai.*`` keys follow the GenAI semantic conventions,
``opentelemetry-semantic-conventions`` 0.67b1; a test checks the keys against it):

- ``invoke_agent butterfly-planner-{variant}``: the decision, a root span (its own trace);
- ``chat {model}``: one per LLM call, with token counts, finish reason and validity;
- ``execute_tool {tool}``: one per registry call (in-process or over MCP);
- ``decision_gate``: the world gate's verdict, added to the decision's trace afterwards.

What spans never carry: prompt or reply text, the scenario family, a seed, the config hash
or any true world parameter. Episodes are linked only by an opaque ``butterfly.episode.id``
that the caller chooses (``episode_scope``); the mapping to family and seed lives in result
files. Spans are exported as JSON lines (``JsonlSpanExporter``).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Generator, Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, Tracer
from opentelemetry.util.types import AttributeValue

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

TRACER_NAME = "butterfly"
SERVICE_NAME = "butterfly"

# GenAI semantic-convention keys (gen_ai.*), as published in semconv 0.67b1.
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"  # includes cache reads and writes
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_TYPE = "gen_ai.tool.type"

OP_INVOKE_AGENT = "invoke_agent"
OP_CHAT = "chat"
OP_EXECUTE_TOOL = "execute_tool"
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_MOCK = "butterfly.mock"  # custom value: the deterministic test client

EPISODE_ID = "butterfly.episode.id"

_provider: TracerProvider | None = None
_episode: ContextVar[Mapping[str, AttributeValue] | None] = ContextVar(
    "butterfly_episode", default=None
)


# --------------------------------------------------------------------------- spans


def tracer() -> Tracer:
    """The configured tracer, or the global one (a no-op until a provider is installed)."""
    if _provider is not None:
        return _provider.get_tracer(TRACER_NAME)
    return trace.get_tracer(TRACER_NAME)


@contextlib.contextmanager
def episode_scope(episode_id: str) -> Generator[None, None, None]:
    """Tag every decision span started inside with an opaque episode id (never family/seed)."""
    token = _episode.set({EPISODE_ID: episode_id})
    try:
        yield
    finally:
        _episode.reset(token)


def activate(span: Span, end_on_exit: bool) -> contextlib.AbstractContextManager[Span]:
    """Make ``span`` current (children nest under it); end it on exit if asked."""
    return trace.use_span(span, end_on_exit=end_on_exit)


def start_decision(
    variant: str, day: int, interface: str, extra: Mapping[str, AttributeValue] | None = None
) -> Span:
    """Start (not enter) a decision's root span: each decision is its own trace."""
    agent = f"butterfly-planner-{variant}"
    attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: OP_INVOKE_AGENT,
        GEN_AI_AGENT_NAME: agent,
        "butterfly.variant": variant,
        "butterfly.decision.day": day,
        "butterfly.interface": interface,
        **(_episode.get() or {}),
        **(extra or {}),
    }
    return tracer().start_span(f"{OP_INVOKE_AGENT} {agent}", context=Context(), attributes=attrs)


def decision_outcome(
    *,
    source: str,
    plan_id: str | None,
    rollouts_used: int,
    rollout_budget: int,
    tool_calls: int,
    llm_calls: int,
    retries: int,
    fallback_reason: str | None,
) -> dict[str, AttributeValue]:
    attrs: dict[str, AttributeValue] = {
        "butterfly.decision.source": source,
        "butterfly.rollouts.used": rollouts_used,
        "butterfly.rollouts.budget": rollout_budget,
        "butterfly.decision.tool_calls": tool_calls,
        "butterfly.decision.llm_calls": llm_calls,
        "butterfly.decision.retries": retries,
    }
    if plan_id is not None:
        attrs["butterfly.decision.plan_id"] = plan_id
    if fallback_reason is not None:
        attrs["butterfly.decision.fallback_reason"] = fallback_reason
    return attrs


def record_gate_verdict(decision: Span, day: int, accepted: bool, reason: str | None) -> None:
    """Add the world gate's verdict to ``decision``'s trace (it arrives after the decision)."""
    attrs: dict[str, AttributeValue] = {
        "butterfly.decision.day": day,
        "butterfly.gate.accepted": accepted,
    }
    if reason is not None:
        attrs["butterfly.gate.reason"] = reason
    ctx = trace.set_span_in_context(decision, Context())
    tracer().start_span("decision_gate", context=ctx, attributes=attrs).end()


@contextlib.contextmanager
def chat_span(
    provider: str, model: str, max_tokens: int, stage: str
) -> Generator[Span, None, None]:
    attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: OP_CHAT,
        GEN_AI_PROVIDER_NAME: provider,
        GEN_AI_REQUEST_MODEL: model,
        GEN_AI_REQUEST_MAX_TOKENS: max_tokens,
        "butterfly.llm.stage": stage,
    }
    with tracer().start_as_current_span(f"{OP_CHAT} {model}", attributes=attrs) as span:
        yield span


@contextlib.contextmanager
def tool_span(name: str) -> Generator[Span, None, None]:
    attrs: dict[str, AttributeValue] = {
        GEN_AI_OPERATION_NAME: OP_EXECUTE_TOOL,
        GEN_AI_TOOL_NAME: name,
        GEN_AI_TOOL_TYPE: "function",
    }
    with tracer().start_as_current_span(f"{OP_EXECUTE_TOOL} {name}", attributes=attrs) as span:
        yield span


# --------------------------------------------------------------------------- setup (SDK)


class JsonlSpanExporter:
    """Append each finished span to a file as one line of OTLP-style JSON."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        from opentelemetry.sdk.trace.export import SpanExportResult

        for span in spans:
            self._file.write(json.dumps(json.loads(span.to_json(indent=None))) + "\n")
        self._file.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._file.close()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        self._file.flush()
        return True


def configure(
    exporter: SpanExporter | JsonlSpanExporter,
    resource: Mapping[str, str] | None = None,
    set_global: bool = False,
) -> TracerProvider:
    """Install an SDK tracer provider that exports every span synchronously.

    ``set_global`` also makes it the process-wide provider, so libraries that trace through
    the global API (the MCP SDK's request spans) are exported too; OpenTelemetry allows that
    only once per process. ``resource`` must not name a family, seed or config hash.
    """
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    global _provider
    shutdown()
    provider = TracerProvider(
        resource=Resource.create({"service.name": SERVICE_NAME, **(resource or {})})
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # type: ignore[arg-type]
    _provider = provider
    if set_global:
        trace.set_tracer_provider(provider)
    return provider


def configure_jsonl(
    path: Path, resource: Mapping[str, str] | None = None, set_global: bool = False
) -> TracerProvider:
    return configure(JsonlSpanExporter(path), resource, set_global)


def shutdown() -> None:
    """Flush and detach the provider installed by ``configure`` (spans become no-ops)."""
    global _provider
    if _provider is not None:
        _provider.shutdown()
        _provider = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Spans written by ``JsonlSpanExporter``."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
