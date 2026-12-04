"""No hidden state reaches the LLM planner: not through any tool, prompt or record.

Three angles: (1) hidden futures can be tampered without changing anything the planner
saw before they happen; (2) prompts and every tool output never name the scenario family
(nor say seed/family/scenario) and never contain the episode seed or the config hash;
(3) structurally, the planner and the tool context cannot even receive world-side types.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import typing
from collections.abc import Iterator

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

from agents.llm_clients import HeuristicMock
from agents.planner import LLMPlannerPolicy
from agents.tools import DecisionContext, ToolRegistry, tool_output_json
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import PipeFailure
from tests.llm_helpers import planner

SEED = 918273  # distinctive, so a leaked seed is detectable in text
FORBIDDEN_TYPES = ("Episode", "SimState", "Exogenous", "PipeFailure", "MismatchDraw", "Noise")


def _decisions_before(pol: LLMPlannerPolicy, day: int) -> list[str]:
    return [r.model_dump_json() for r in pol.records if r.day < day]


@settings(max_examples=6, deadline=None)
@given(
    cutoff=st.integers(min_value=8, max_value=60),
    inflow_scale=st.floats(min_value=0.2, max_value=3.0),
    fail_offset=st.integers(min_value=1, max_value=20),
    variant=st.sampled_from(["B", "D"]),
)
def test_hidden_future_does_not_change_earlier_decisions(
    cutoff: int, inflow_scale: float, fail_offset: int, variant: str
) -> None:
    from simulation.config import load_agent, load_scenarios, load_world

    world, scen, agent = load_world(), load_scenarios(), load_agent()
    ep = make_episode(world, scen, "pipe_failure", "moderate", 3)
    exo = ep.exogenous
    keep_failure = exo.failure is not None and exo.failure.day < cutoff
    tampered = dataclasses.replace(
        exo,
        inflow_ml=exo.inflow_ml[:cutoff] + tuple(x * inflow_scale for x in exo.inflow_ml[cutoff:]),
        failure=exo.failure
        if keep_failure
        else PipeFailure(day=cutoff + fail_offset, leakage_increase=0.2, q_max_factor=0.3),
    )
    runs: list[list[str]] = []
    for e in (ep, dataclasses.replace(ep, exogenous=tampered)):
        pol = planner(e, variant, HeuristicMock(), agent, world)
        run_episode(e, pol)
        runs.append(_decisions_before(pol, cutoff))
    assert runs[0] and runs[0] == runs[1]


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    outputs: list[str] = []
    real = ToolRegistry.call

    def spy(
        self: ToolRegistry, name: str, args: typing.Mapping[str, typing.Any] | None = None
    ) -> BaseModel:
        out = real(self, name, args)
        outputs.append(tool_output_json(out))
        return out

    monkeypatch.setattr(ToolRegistry, "call", spy)
    yield outputs


@pytest.mark.parametrize("variant", ["B", "D"])
def test_no_family_seed_or_hash_in_prompts_or_tool_outputs(
    variant: str,
    captured: list[str],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
) -> None:
    words = [*scenarios_cfg.families, "seed", "family", "scenario"]
    forbidden = re.compile("|".join(re.escape(w) for w in words), re.IGNORECASE)
    seed_re = re.compile(rf"(?<![\d.]){SEED}(?!\d)")
    assert forbidden.search("a Drought here") and seed_re.search(f"day {SEED},")  # self-check
    assert not seed_re.search(f"0.{SEED}5")  # a float that merely contains the digits
    for family in scenarios_cfg.families:
        ep = make_episode(world_cfg, scenarios_cfg, family, "moderate", SEED)
        mock = HeuristicMock()
        pol = planner(ep, variant, mock, agent_cfg, world_cfg)
        run_episode(ep, pol)
        prompts = [m.content for r in mock.requests for m in r.messages]
        records = [r.model_dump_json(exclude={"model"}) for r in pol.records]
        texts = prompts + captured + records
        assert len(captured) > 4 * len(pol.records)
        for text in texts:
            assert not forbidden.search(text), forbidden.search(text)
            assert not seed_re.search(text)
            assert ep.config_hash not in text
        captured.clear()


def _annotation_text(obj: object) -> str:
    hints = typing.get_type_hints(obj)
    return " ".join(str(v) for v in hints.values())


def test_planner_and_tool_context_cannot_receive_world_types() -> None:
    ctx_types = _annotation_text(DecisionContext)
    init_types = _annotation_text(LLMPlannerPolicy.__init__)
    for name in FORBIDDEN_TYPES:
        assert name not in ctx_types, name
        assert name not in init_types, name
    assert "Episode" not in str(inspect.signature(ToolRegistry.__init__))


def test_episode_type_is_never_passed_to_the_planner_factory() -> None:
    from agents.planner import make_llm_planner

    assert "Episode" not in _annotation_text(make_llm_planner)
    assert Episode.__doc__ and "never hand this to a planner" in Episode.__doc__
