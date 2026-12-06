"""The decision config hash (SPEC v0.4 §8.4): what can change a decision is inside it,
transport and accounting settings are not."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from simulation.config import (
    ACCOUNTING_FIELDS,
    REQUEST_FIELDS,
    TRANSPORT_FIELDS,
    AgentConfig,
    HostedConfig,
    config_hash,
    decision_config_hash,
    decision_view,
    legacy_agent_config_hash,
)


def _with_hosted(agent: AgentConfig, **update: Any) -> AgentConfig:
    hosted = agent.llm.hosted.model_copy(update=update)
    return agent.model_copy(update={"llm": agent.llm.model_copy(update={"hosted": hosted})})


def _with_llm(agent: AgentConfig, **update: Any) -> AgentConfig:
    return agent.model_copy(update={"llm": agent.llm.model_copy(update=update)})


def test_field_lists_are_exact() -> None:
    assert REQUEST_FIELDS == (
        "request_timeout_s",
        "http_retries",
        "retry_backoff_initial_s",
        "retry_backoff_max_s",
        "retry_jitter_frac",
        "retry_jitter_seed",
        "retry_after_max_s",
    )
    assert (*REQUEST_FIELDS, "cost_cap_usd", "worst_case_chars_per_token") == TRANSPORT_FIELDS
    assert ACCOUNTING_FIELDS == ("api_key_env", "env_file", "pricing_source", "pricing_checked")


def test_decision_view_keeps_every_other_hosted_field(agent_cfg: AgentConfig) -> None:
    """A new HostedConfig field lands inside the decision hash unless listed as excluded."""
    hosted = decision_view(agent_cfg)["llm"]["hosted"]
    excluded = {*TRANSPORT_FIELDS, *ACCOUNTING_FIELDS}
    assert set(hosted) == set(HostedConfig.model_fields) - excluded
    assert set(hosted) == {
        "thinking",
        "effort",
        "max_tokens_by_step",
        "thinking_allowance_tokens",
        "cache_ttl",
        "cache_conversation",
        "models",
    }
    for model in hosted["models"].values():
        assert set(model) == {"thinking_off", "max_prompt_tokens"}
    view = decision_view(agent_cfg)
    assert "cache_path" not in view["llm"] and view["llm"]["max_retries"] == 1
    assert set(view) == {"rule_controller", "static_rule", "search", "plan_library", "llm"}


def _budget_25(a: AgentConfig) -> AgentConfig:
    return a.model_copy(update={"search": a.search.model_copy(update={"rollout_budget": 25})})


DECISION_CHANGES: dict[str, Callable[[AgentConfig], AgentConfig]] = {
    "llm.max_retries": lambda a: _with_llm(a, max_retries=2),  # invalid replies before A+
    "llm.prompt_version": lambda a: _with_llm(a, prompt_version="x"),
    "llm.model": lambda a: _with_llm(a, model="claude-haiku-5-5"),
    "llm.max_tool_calls_per_decision": lambda a: _with_llm(a, max_tool_calls_per_decision=29),
    "llm.hosted.effort": lambda a: _with_hosted(a, effort="high"),
    "llm.hosted.max_tokens_by_step": lambda a: _with_hosted(a, max_tokens_by_step={"B": 1}),
    "search.rollout_budget": _budget_25,
}


@pytest.mark.parametrize("name", sorted(DECISION_CHANGES))
def test_a_decision_setting_changes_the_decision_hash(agent_cfg: AgentConfig, name: str) -> None:
    changed = DECISION_CHANGES[name](agent_cfg)
    assert decision_config_hash(changed) != decision_config_hash(agent_cfg)
    assert legacy_agent_config_hash(changed) != legacy_agent_config_hash(agent_cfg)


@pytest.mark.parametrize(
    "update",
    [
        {"request_timeout_s": 30.0},
        {"http_retries": 5},
        {"retry_after_max_s": 1.0},
        {"retry_backoff_initial_s": 1.0, "retry_backoff_max_s": 2.0, "retry_jitter_frac": 0.0},
        {"retry_jitter_seed": 7},
        {"cost_cap_usd": 99.0},
        {"worst_case_chars_per_token": 1.0},
        {"pricing_checked": "2030-01-01", "env_file": "other.env"},
    ],
)
def test_transport_settings_leave_the_decision_hash(
    agent_cfg: AgentConfig, update: dict[str, Any]
) -> None:
    changed = _with_hosted(agent_cfg, **update)
    assert decision_config_hash(changed) == decision_config_hash(agent_cfg)
    assert config_hash(changed) != config_hash(agent_cfg)  # the full hash still sees them


def test_cache_path_and_prices_leave_the_decision_hash(agent_cfg: AgentConfig) -> None:
    hosted = agent_cfg.llm.hosted
    sonnet = hosted.models["claude-sonnet-5-5"]
    prices = sonnet.prices_usd_per_mtok.model_copy(update={"output": 99.0})
    models = {
        **hosted.models,
        "claude-sonnet-5-5": sonnet.model_copy(update={"prices_usd_per_mtok": prices}),
    }
    changed = _with_llm(_with_hosted(agent_cfg, models=models), cache_path="elsewhere.jsonl")
    assert decision_config_hash(changed) == decision_config_hash(agent_cfg)


def test_legacy_hash_ignores_the_v04_request_settings(agent_cfg: AgentConfig) -> None:
    """Pre-v0.4 runs are checked by the full hash they would have had: request settings of
    v0.4 do not enter it (they are replaced by the old two)."""
    changed = _with_hosted(agent_cfg, request_timeout_s=10.0, http_retries=0)
    assert legacy_agent_config_hash(changed) == legacy_agent_config_hash(agent_cfg)
    assert legacy_agent_config_hash(agent_cfg) != config_hash(agent_cfg)
