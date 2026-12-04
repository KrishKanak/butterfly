"""Planner loop with a scripted mock LLM: staging, sample allocation, retry, A+ fallback."""

from __future__ import annotations

import dataclasses
import json

import pytest

from agents.baselines import make_a_plus
from agents.llm_clients import (
    ChatMessage,
    HeuristicMock,
    LLMClientError,
    LLMRequest,
    ScriptedMock,
    ScriptExhaustedError,
    prompt_sections,
)
from agents.planner import LLMPlannerPolicy
from agents.schemas import DecisionRecord
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import Observation
from tests.llm_helpers import (
    b_commit,
    commit,
    final,
    first_obs,
    plan,
    planner,
    propose,
    revise,
)

VALID_PROPOSAL = propose(plan(3, n=10), plan(2, n=5), plan(1, n=3))
VALID_COST = 10 + 5 + 3 + 3  # the baseline r0 gets the least-sampled plan's count


@pytest.fixture
def ep(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> Episode:
    return make_episode(world_cfg, scenarios_cfg, "drought", "moderate", 0)


@pytest.fixture
def obs(ep: Episode) -> Observation:
    return first_obs(ep)


def _decide(
    ep: Episode,
    obs: Observation,
    variant: str,
    script: list[str],
    agent: AgentConfig,
    world: WorldConfig,
) -> tuple[LLMPlannerPolicy, DecisionRecord, ScriptedMock]:
    mock = ScriptedMock(script)
    pol = planner(ep, variant, mock, agent, world)
    pol.decide(obs)
    assert len(mock.requests) == len(script), "planner did not use the whole script"
    return pol, pol.records[-1], mock


def _a_plus_actions(obs: Observation, agent: AgentConfig, world: WorldConfig) -> list[object]:
    return [a.model_dump() for a in make_a_plus(agent.static_rule, world).decide(obs)]


# --------------------------------------------------------------------------- D happy paths


def test_d_simulates_then_commits(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _, rec, _ = _decide(ep, obs, "D", [VALID_PROPOSAL, commit("r3|-|-")], agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.plan_id == "r3|-|-" and rec.retries == 0
    assert rec.actions == [{"kind": "set_restriction", "level": 3}]
    sims = [c for c in rec.tool_calls if c.name == "simulate_plan"]
    assert [c.rollouts_charged for c in sims] == [10, 5, 3, 3]  # baseline last, min samples
    assert rec.rollouts_used == VALID_COST <= rec.rollout_budget
    names = [c.name for c in rec.tool_calls]
    assert names[:4] == ["observe_world", "get_forecast", "list_actions", "get_history"]
    assert names[-2:] == ["compare_plans", "propose_commit"]


def test_d_may_commit_the_baseline(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _, rec, _ = _decide(ep, obs, "D", [VALID_PROPOSAL, commit("r0|-|-")], agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.plan_id == "r0|-|-"


def test_revision_charges_only_extra_samples(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    script = [
        propose(plan(3, n=5), plan(2, n=5), plan(1, n=5)),  # 15 + baseline 5
        revise(plan(3, n=10), plan(3, "south_ring", n=4)),  # +5 and +4
        final("r3|south_ring|-"),
    ]
    _, rec, mock = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    assert rec.plan_id == "r3|south_ring|-" and rec.rollouts_used == 20 + 9
    assert [r.schema_name for r in mock.requests] == ["ProposePlans", "DChoice", "DFinalCommit"]
    assert sum(c.name == "compare_plans" for c in rec.tool_calls) == 2


def test_final_table_is_a_head_to_head_of_the_revised_plans(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    """After revising r3 and r2 to 10 samples, they are ranked on all 10 shared samples, not
    on the 5 the (unrevised) baseline has."""
    script = [
        propose(plan(3, n=5), plan(2, n=5), plan(1, n=5)),
        revise(plan(3, n=10), plan(2, n=10)),
        final("r3|-|-"),
    ]
    _, rec, mock = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    tables = [prompt_sections(r.messages)["compare_plans"] for r in mock.requests[1:]]
    assert tables[0]["shared_samples"] == 5 and len(tables[0]["rows"]) == 4
    assert tables[1]["shared_samples"] == 10
    assert {r["plan_id"] for r in tables[1]["rows"]} == {"r3|-|-", "r2|-|-"}
    assert all(r["n"] == 10 for r in tables[1]["rows"])
    assert rec.plan_id == "r3|-|-"


def test_first_round_plan_may_be_committed_after_revision(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    script = [VALID_PROPOSAL, revise(plan(3, n=10)), final("r1|-|-")]
    _, rec, _ = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.plan_id == "r1|-|-"


def test_world_gate_verdict_reaches_records_and_history(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    pol = planner(ep, "B", ScriptedMock([b_commit(3), b_commit(2)]), agent_cfg, world_cfg)
    pol.decide(obs)
    reason = "action 1 (start_repair): insufficient budget for repair"
    pol.on_gate_verdict(obs.day, False, reason)
    assert (pol.records[0].gate_accepted, pol.records[0].gate_reason) == (False, reason)
    pol.decide(dataclasses.replace(obs, day=obs.day + 7))
    transcript = pol.records[1].transcript
    assert transcript is not None
    history = prompt_sections([ChatMessage(m.role, m.content) for m in transcript])
    [past] = history["get_history"]["decisions"]
    assert (past["gate_accepted"], past["gate_reason"]) == (False, reason)
    with pytest.raises(ValueError):
        pol.on_gate_verdict(obs.day + 99, True, None)


# --------------------------------------------------------------------------- invalid output


def test_malformed_json_then_valid_is_one_retry(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    script = ["{not json", VALID_PROPOSAL, commit("r2|-|-")]
    _, rec, mock = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.retries == 1 and rec.plan_id == "r2|-|-"
    assert [c.valid for c in rec.llm_calls] == [False, True, True]
    assert "invalid" in mock.requests[1].messages[-1].content  # the error was shown


def test_two_invalid_outputs_fall_back_to_a_plus_with_zero_rollouts(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    pol, rec, _ = _decide(ep, obs, "D", ["{not json", "{}"], agent_cfg, world_cfg)
    assert rec.source == "fallback" and rec.plan_id is None
    assert rec.actions == _a_plus_actions(obs, agent_cfg, world_cfg)
    assert rec.rollouts_used == 0
    assert rec.fallback_reason and "invalid output" in rec.fallback_reason
    assert pol.records == [rec]


def test_fallback_after_simulation_charges_nothing_extra(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    script = [VALID_PROPOSAL, commit("r3|south_ring|-"), commit("r9|-|-")]
    _, rec, _ = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    assert rec.source == "fallback" and rec.rollouts_used == VALID_COST
    assert rec.actions == _a_plus_actions(obs, agent_cfg, world_cfg)


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        (json.dumps({"plans": [plan(3, n=5)] * 3, "rationale": "x", "extra": 1}), "schema"),
        (propose(plan(7, n=5), plan(2, n=5), plan(1, n=5)), "schema"),  # level out of range
        (propose(plan(3, None, 9, n=5), plan(2, n=5), plan(1, n=5)), "import_option"),
        (propose(plan(3, "emergency_main", n=5), plan(2, n=5), plan(1, n=5)), "infeasible"),
        (propose(plan(3, n=5), plan(2, n=5)), "propose 3 to 5"),
        (propose(plan(3, n=5), plan(3, n=6), plan(1, n=5)), "duplicates"),
        (propose(plan(3, n=11), plan(2, n=5), plan(1, n=5)), "n_samples"),
        ('{"plans": [{"restriction": 3, "n_samples": NaN}], "rationale": "x"}', "schema"),
        ('{"tool": "simulate_plan"}', "schema"),
    ],
)
def test_each_invalid_proposal_is_retried(
    ep: Episode,
    obs: Observation,
    agent_cfg: AgentConfig,
    world_cfg: WorldConfig,
    bad: str,
    fragment: str,
) -> None:
    _, rec, _ = _decide(ep, obs, "D", [bad, VALID_PROPOSAL, commit("r3|-|-")], agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.retries == 1
    assert fragment in (rec.llm_calls[0].error or "")
    assert rec.rollouts_used == VALID_COST  # the invalid proposal charged nothing


def test_commit_of_unsimulated_plan_is_invalid(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    script = [VALID_PROPOSAL, commit("r3|south_ring|-"), commit("r3|-|-")]
    _, rec, _ = _decide(ep, obs, "D", script, agent_cfg, world_cfg)
    assert rec.plan_id == "r3|-|-" and rec.retries == 1
    assert "not simulated" in (rec.llm_calls[1].error or "")


def test_over_budget_proposal_is_invalid(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    small = agent_cfg.model_copy(
        update={"search": agent_cfg.search.model_copy(update={"rollout_budget": 20})}
    )
    over = propose(plan(3, n=10), plan(2, n=10), plan(1, n=10))
    ok = propose(plan(3, n=5), plan(2, n=5), plan(1, n=5))
    _, rec, _ = _decide(ep, obs, "D", [over, ok, commit("r3|-|-")], small, world_cfg)
    assert "40 rollouts but only 20 remain" in (rec.llm_calls[0].error or "")
    assert rec.rollouts_used == 20 and rec.rollout_budget == 20


def test_over_budget_revision_is_invalid(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    small = agent_cfg.model_copy(
        update={"search": agent_cfg.search.model_copy(update={"rollout_budget": 25})}
    )
    script = [
        propose(plan(3, n=5), plan(2, n=5), plan(1, n=5)),  # 20 used, 5 left
        revise(plan(3, n=10), plan(2, n=10)),  # needs 10
        commit("r2|-|-"),
    ]
    _, rec, _ = _decide(ep, obs, "D", script, small, world_cfg)
    assert rec.plan_id == "r2|-|-" and rec.rollouts_used == 20 and rec.retries == 1


def test_llm_call_limit_falls_back(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    tight = agent_cfg.model_copy(
        update={
            "llm": agent_cfg.llm.model_copy(
                update={"max_llm_calls_per_decision": 1, "max_retries": 5}
            )
        }
    )
    _, rec, _ = _decide(ep, obs, "D", ["{}"], tight, world_cfg)
    assert rec.source == "fallback" and rec.fallback_reason == "LLM call limit reached"


def test_backend_error_is_retried(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    def boom(_: LLMRequest) -> str:
        raise LLMClientError("connection refused")

    mock = ScriptedMock([boom, VALID_PROPOSAL, commit("r3|-|-")])
    pol = planner(ep, "D", mock, agent_cfg, world_cfg)
    pol.decide(obs)
    rec = pol.records[-1]
    assert rec.source == "llm" and rec.retries == 1
    assert rec.llm_calls[0].error == "backend error: connection refused"


def test_fenced_json_is_accepted(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    fenced = f"```json\n{VALID_PROPOSAL}\n```"
    _, rec, _ = _decide(ep, obs, "D", [fenced, commit("r3|-|-")], agent_cfg, world_cfg)
    assert rec.retries == 0


def test_script_overrun_is_a_test_failure(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    pol = planner(ep, "D", ScriptedMock([VALID_PROPOSAL]), agent_cfg, world_cfg)
    with pytest.raises(ScriptExhaustedError):
        pol.decide(obs)


# --------------------------------------------------------------------------- B


def test_b_commits_without_simulation(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _, rec, mock = _decide(ep, obs, "B", [b_commit(2, "south_ring")], agent_cfg, world_cfg)
    assert rec.source == "llm" and rec.plan_id == "r2|south_ring|-"
    assert rec.rollouts_used == 0 and rec.rollout_budget == 0
    assert not {"simulate_plan", "compare_plans"} & {c.name for c in rec.tool_calls}
    prompt = "\n".join(m.content for m in mock.requests[0].messages)
    assert "simulate_plan" not in prompt and "compare_plans" not in prompt


def test_b_asking_for_simulation_is_invalid(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    ask = json.dumps({"tool": "simulate_plan", "args": {"plan": plan(3), "n_samples": 5}})
    _, rec, _ = _decide(ep, obs, "B", [ask, b_commit(3)], agent_cfg, world_cfg)
    assert rec.retries == 1 and rec.plan_id == "r3|-|-" and rec.rollouts_used == 0


def test_b_gate_rejection_is_invalid_then_fallback(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    poor = dataclasses.replace(obs, budget_usd=1_000_000.0)
    script = [b_commit(3, "north_trunk"), b_commit(3, "south_ring")]
    _, rec, _ = _decide(ep, poor, "B", script, agent_cfg, world_cfg)
    assert rec.source == "fallback"
    assert all("budget" in (c.error or "") for c in rec.llm_calls)
    assert rec.actions == _a_plus_actions(poor, agent_cfg, world_cfg)


# --------------------------------------------------------------------------- records


def test_records_are_deterministic(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    dumps: list[list[str]] = []
    for _ in range(2):
        ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 1)
        pol = planner(ep, "D", HeuristicMock(), agent_cfg, world_cfg)
        run_episode(ep, pol)
        dumps.append([r.model_dump_json() for r in pol.records])
    assert dumps[0] == dumps[1]


def test_transcript_matches_what_the_llm_saw(
    ep: Episode, obs: Observation, agent_cfg: AgentConfig, world_cfg: WorldConfig
) -> None:
    _, rec, mock = _decide(ep, obs, "D", [VALID_PROPOSAL, commit("r3|-|-")], agent_cfg, world_cfg)
    assert rec.transcript is not None
    last = mock.requests[-1].messages
    assert [(m.role, m.content) for m in last] == [
        (m.role, m.content) for m in rec.transcript[: len(last)]
    ]
    assert rec.transcript[-1].role == "assistant"
