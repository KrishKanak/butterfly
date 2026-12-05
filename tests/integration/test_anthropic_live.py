"""Opt-in live check of the Anthropic client: ``pytest -m anthropic``.

Makes one small real call to Claude Haiku 5.5 (well under $0.01) with a BCommit prompt.
Excluded from the default run by the ``anthropic`` marker; skipped if no key is available.
The key is read from the environment or .env and never printed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.anthropic_client import AnthropicClient
from agents.costs import CostMeter
from agents.env import api_key_present, read_api_key
from agents.llm_clients import ChatMessage, LLMRequest
from agents.prompts import SYSTEM_B, schema_json
from agents.schemas import BCommit
from simulation.config import CONFIG_DIR, AgentConfig

pytestmark = pytest.mark.anthropic
LIVE_CAP_USD = 0.05  # $; hard cap for this test


def test_live_haiku_returns_schema_valid_json(agent_cfg: AgentConfig) -> None:
    hosted = agent_cfg.llm.hosted
    env_file = CONFIG_DIR.parent / hosted.env_file
    if not api_key_present(hosted.api_key_env, env_file):
        pytest.skip(f"{hosted.api_key_env} not set")
    meter = CostMeter(LIVE_CAP_USD)
    client = AnthropicClient(hosted, meter, read_api_key(hosted.api_key_env, Path(env_file)))
    request = LLMRequest(
        messages=(
            ChatMessage("system", SYSTEM_B),
            ChatMessage(
                "user",
                "Storage is 35% of capacity, no failure, budget is ample. Choose one plan to "
                "commit. Reply with one JSON object for schema BCommit.",
            ),
        ),
        schema_name="BCommit",
        model="claude-haiku-5-5",
        temperature=0.0,
        max_tokens=512,
        output_schema=schema_json(BCommit),
        effort="low",
        thinking="off",
    )
    r = client.complete(request)
    BCommit.model_validate_json(r.text)
    assert r.usage is not None and r.usage.output_tokens > 0 and not r.tokens_estimated
    assert r.served_model is not None and r.served_model.startswith("claude-haiku-5-5")
    assert 0 < meter.spent_usd < LIVE_CAP_USD
