"""Shared setup for hosted (Anthropic API) runs: client construction and run metadata.

The API key is read once, passed straight to the SDK client, and never printed or written.
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from agents.anthropic_client import AnthropicClient
from agents.costs import CostMeter
from agents.env import MissingAPIKeyError, read_api_key
from simulation.config import CONFIG_DIR, AgentConfig, config_hash, decision_config_hash

REPO = CONFIG_DIR.parent


def hosted_agent(agent: AgentConfig, model: str, thinking: str | None = None) -> AgentConfig:
    """The agent config with the hosted backend and ``model`` selected."""
    hosted = agent.llm.hosted
    if model not in hosted.models:
        raise SystemExit(f"model {model!r} has no price table in config/agent.yaml")
    if thinking is not None:
        hosted = hosted.model_copy(update={"thinking": thinking})
    llm = agent.llm.model_copy(update={"backend": "hosted", "model": model, "hosted": hosted})
    return agent.model_copy(update={"llm": llm})


def make_client(agent: AgentConfig, meter: CostMeter) -> AnthropicClient:
    hosted = agent.llm.hosted
    try:
        key = read_api_key(hosted.api_key_env, REPO / hosted.env_file)
    except MissingAPIKeyError as exc:
        raise SystemExit(str(exc)) from None
    return AnthropicClient(hosted, meter, key)


def api_version() -> str:
    """The ``anthropic-version`` header the installed SDK sends."""
    from anthropic._constants import ANTHROPIC_API_VERSION  # pyright: ignore[reportPrivateUsage]

    return ANTHROPIC_API_VERSION


def run_metadata(agent: AgentConfig) -> dict[str, Any]:
    """What every hosted result file records about how the calls were made."""
    llm, hosted = agent.llm, agent.llm.hosted
    return {
        "model": llm.model,
        "backend": llm.backend,
        "prompt_version": llm.prompt_version,
        "thinking": hosted.effective_thinking(llm.model),
        "effort": hosted.effort,
        "max_tokens_by_step": dict(hosted.max_tokens_by_step),
        "thinking_allowance_tokens": hosted.thinking_allowance_tokens,
        "cache_conversation": hosted.cache_conversation,
        "cache_ttl": hosted.cache_ttl,
        "anthropic_sdk_version": version("anthropic"),
        "anthropic_api_version": api_version(),
        "prices_usd_per_mtok": hosted.models[llm.model].prices_usd_per_mtok.model_dump(),
        "pricing_source": hosted.pricing_source,
        "pricing_checked": hosted.pricing_checked,
        "agent_config_hash": config_hash(agent),  # everything, transport included
        "decision_config_hash": decision_config_hash(agent),  # what can change decisions
        "transport": {
            "request_timeout_s": hosted.request_timeout_s,
            "http_retries": hosted.http_retries,
            "retry_after_max_s": hosted.retry_after_max_s,
        },
    }


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values), q)) if values else None


def out_path(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
