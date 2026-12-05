"""Compact prompt format (prompt version 3b-3): rounding, column tables, omitted nulls, and a
system block that no longer repeats the reply schemas."""

from __future__ import annotations

import json
import re

import pytest

from agents.llm_clients import HeuristicMock, prompt_sections
from agents.prompts import SYSTEM_B, SYSTEM_D, compact, expand
from simulation.config import AgentConfig, ScenariosConfig, WorldConfig
from simulation.runner import make_episode
from tests.llm_helpers import first_obs, planner


def test_floats_rounded_to_significant_digits() -> None:
    assert compact(4658.735028820989, 4) == 4659
    assert compact(52.149311947878516, 4) == 52.15
    assert compact(0.8714604754134383, 4) == 0.8715
    assert compact(0.00767, 4) == 0.00767
    assert compact(10000000.0, 4) == 10000000
    assert compact(0.0, 4) == 0
    # Ints, bools and strings are untouched.
    assert compact(True, 4) is True and compact(7, 4) == 7 and compact("r3|-|-", 4) == "r3|-|-"


def test_records_become_tables_that_expand_back_with_nulls() -> None:
    records = [
        {"id": "pressure_mgmt", "leakage_reduction_pct_points": 3.0, "reason": None},
        {"id": "emergency_main", "leakage_reduction_pct_points": None, "reason": "locked"},
    ]
    table = compact(records, 4)
    assert table == {
        "columns": ["id", "leakage_reduction_pct_points", "reason"],
        "rows": [["pressure_mgmt", 3, None], ["emergency_main", None, "locked"]],
    }
    # Table cells keep nulls: a null published reduction marks the emergency repair.
    assert expand(table) == [
        {"id": "pressure_mgmt", "leakage_reduction_pct_points": 3, "reason": None},
        {"id": "emergency_main", "leakage_reduction_pct_points": None, "reason": "locked"},
    ]


def test_null_fields_omitted_outside_tables_and_short_lists_kept() -> None:
    assert compact({"day": 7, "failure_day": None, "imports": []}, 4) == {"day": 7, "imports": []}
    assert compact([{"a": 1.0, "b": None}], 4) == [{"a": 1}]  # one record: not a table


def test_non_json_values_are_refused() -> None:
    with pytest.raises(TypeError, match="not a JSON value"):
        compact(object(), 4)


def test_planner_prompt_uses_tables_and_the_mock_still_reads_it(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, agent_cfg: AgentConfig
) -> None:
    mock = HeuristicMock()
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 0)
    pol = planner(ep, "D", mock, agent_cfg, world_cfg)
    pol.decide(first_obs(ep))
    assert pol.records[0].source == "llm"
    context = mock.requests[0].messages[1].content
    body = re.search(r"## list_actions\n```json\n(.*?)\n```", context, re.S)
    assert body is not None
    raw = json.loads(body.group(1))
    assert set(raw["repairs"]) == {"columns", "rows"}  # sent as a table
    parsed = prompt_sections(mock.requests[0].messages)["list_actions"]
    ids = [r["id"] for r in parsed["repairs"]]
    assert "emergency_main" in ids
    # The emergency repair keeps its null published reduction through the table form.
    emergency = parsed["repairs"][ids.index("emergency_main")]
    assert emergency["leakage_reduction_pct_points"] is None
    # No float in the prompt carries more than the configured significant digits.
    digits = agent_cfg.llm.prompt_significant_digits
    for number in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", context):
        mantissa = number.lstrip("-").split("e")[0].replace(".", "").lstrip("0")
        assert len(mantissa) <= digits, number


def test_system_blocks_keep_the_glossary_but_not_the_reply_schemas() -> None:
    for system in (SYSTEM_B, SYSTEM_D):
        assert "Field glossary" in system
        assert "Reply schemas" not in system and '"properties"' not in system
        assert "A list of records is a table" in system
