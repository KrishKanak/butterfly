"""Prompt templates for Variants B and D (versioned by ``llm.prompt_version`` in agent.yaml).

Prompts carry only tool outputs (JSON, units in field names) and fixed instructions. They
never name a scenario family, a seed or any hidden quantity; a leakage test enforces this.
Each prompt asks for one JSON object and a short rationale, never private reasoning.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

COMMON = """You manage a city water system for a fixed-length episode. Units: water in ML \
(megalitres), money in $ (US dollars), time in days.

Each decision commits one plan, held until the next decision (about weekly, sooner after a \
network failure or when storage runs low). A plan has three parts:
- restriction: water-use restriction level 0-3 (higher cuts discretionary use more);
- repair: the id of one repair to start now (it must be listed as available and feasible), \
or null;
- import_option: the index of one import option from list_actions, or null.

Outcomes are scored by code with a fixed objective (lower is better). Unmet essential \
demand dominates; spending, discretionary shortfall, restriction curtailment, severe-shortage \
days, public satisfaction and ending below 25% storage also count. You do not compute \
scores; you choose. Reply with exactly one JSON object matching the requested schema, no \
other text. Keep rationales to one or two sentences citing the evidence."""

SYSTEM_D = (
    COMMON
    + """

You can test plans in a simulator before committing. Each forecast sample you simulate a \
plan on costs one rollout from this decision's rollout budget. You choose how many samples \
each plan gets (1 to n_samples_max): screen many plans cheaply or test a few carefully. The \
no-change baseline is always simulated too, on as many samples as your least-sampled plan. \
Every plan sees the same sampled futures, so comparisons are paired. After comparing you may \
commit a simulated plan, or revise once with new plans. You may only commit a plan that was \
simulated in this decision (or the no-change baseline)."""
)

SYSTEM_B = (
    COMMON
    + """

You have no simulator: choose one plan from the observation, the forecast, the available \
actions and the recent history."""
)


def section(name: str, data: BaseModel) -> str:
    """A tool output as a named JSON block (what the LLM reads and the mock parses)."""
    return f"## {name}\n```json\n{data.model_dump_json()}\n```"


def schema_block(model: type[BaseModel]) -> str:
    schema = json.dumps(model.model_json_schema(), sort_keys=True, separators=(",", ":"))
    return f"Reply with one JSON object for schema {model.__name__}:\n{schema}"


def context_message(sections: list[str], ask: str, output: type[BaseModel]) -> str:
    return "\n\n".join([*sections, ask, schema_block(output)])


ASK_PROPOSE = (
    "Propose {lo} to {hi} distinct candidate plans and the number of samples for each. The "
    "total rollouts (your plans plus the baseline) must not exceed rollout_budget_remaining."
)
ASK_CHOOSE = (
    "Choose: commit one simulated plan (action=commit, plan_id) or revise once "
    "(action=revise, up to {hi} plans with n_samples; samples already run are not charged "
    "again). Rollouts remaining: {remaining}."
)
ASK_FINAL = "Commit one plan (plan_id). Any plan simulated in this decision may be committed."
ASK_B = "Choose one plan to commit."
RETRY = "Your reply was invalid: {error}. Reply again with one valid JSON object."
