"""Agent evals on cached responses (CI, no network, $0): recorded dev-seed hosted episodes of
the primary model must replay exactly from the committed fixture, and the agent's behavior in
them must meet the planner's contract.

If a change to prompts, schemas, tools or decision settings makes these fail, the decision
config changed: that is the point. Rebuild the fixture only together with a new recorded
pilot (``python -m scripts.make_eval_fixture``), never to make a failing eval pass.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents.llm_clients import ResponseCache
from scripts.hosted_common import hosted_agent
from scripts.replay_hosted import Replay, replay, same_decision_config
from scripts.run_hosted import parse_arm
from simulation.config import AgentConfig, ScenariosConfig

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED: list[dict[str, Any]] = json.loads((FIXTURES / "expected.json").read_text())["episodes"]


def _id(e: dict[str, Any]) -> str:
    return f"{e['variant']}-{e['family']}-seed{e['seed']}"


@pytest.fixture(scope="module")
def replays() -> dict[str, Replay]:
    cache = ResponseCache(FIXTURES / "responses.jsonl")
    out: dict[str, Replay] = {}
    for e in EXPECTED:
        entry = {**e, "decision_records": [{"actions": a} for a in e["actions"]]}
        out[_id(e)] = replay(entry, cache=cache)  # CacheOnlyClient: a miss fails, no API call
    return out


@pytest.mark.parametrize("e", EXPECTED, ids=_id)
def test_decision_config_is_the_recorded_one(e: dict[str, Any], agent_cfg: AgentConfig) -> None:
    _, model, thinking = parse_arm(e["arm"])
    assert same_decision_config(hosted_agent(agent_cfg, model, thinking), e)


@pytest.mark.parametrize("e", EXPECTED, ids=_id)
def test_episode_replays_exactly(e: dict[str, Any], replays: dict[str, Replay]) -> None:
    rep = replays[_id(e)]
    assert [r.actions for r in rep.policy.records] == e["actions"]
    assert rep.score == e["raw_score"]
    assert sum(len(r.llm_calls) for r in rep.policy.records) == e["llm_calls"]


@pytest.mark.parametrize("e", EXPECTED, ids=_id)
def test_every_reply_is_valid_and_no_decision_falls_back(
    e: dict[str, Any], replays: dict[str, Replay]
) -> None:
    recs = replays[_id(e)].policy.records
    assert all(c.valid and c.cached and not c.runaway for r in recs for c in r.llm_calls)
    assert all(r.source == "llm" and r.retries == 0 for r in recs)
    assert all(r.rationale and len(r.rationale) < 300 for r in recs)


@pytest.mark.parametrize("e", EXPECTED, ids=_id)
def test_tool_use_follows_the_variant_contract(
    e: dict[str, Any], replays: dict[str, Replay]
) -> None:
    """B never simulates; D stays within budget and commits a plan it cites as evidence."""
    for r in replays[_id(e)].policy.records:
        names = [t.name for t in r.tool_calls]
        assert r.rollouts_used <= r.rollout_budget
        if e["variant"] == "B":
            assert "simulate_plan" not in names and r.rollouts_used == 0
        else:
            assert names.count("simulate_plan") >= 1 and r.rollouts_used > 0
            assert r.plan_id is not None and r.plan_id in r.evidence


def test_replies_never_name_hidden_state(scenarios_cfg: ScenariosConfig) -> None:
    """The model never saw a family name, seed or scenario, so its replies cannot name them."""
    words = [*scenarios_cfg.families, "scenario", "seed"]
    for line in (FIXTURES / "responses.jsonl").read_text().splitlines():
        text = json.loads(line)["text"].lower()
        assert not any(w in text for w in words), text[:120]
