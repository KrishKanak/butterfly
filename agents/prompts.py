"""Prompt templates for Variants B and D (versioned by ``llm.prompt_version`` in agent.yaml).

Prompts carry only tool outputs (JSON, units in field names) and fixed instructions. They
never name a scenario family, a seed or any hidden quantity; a leakage test enforces this.
Each prompt asks for one JSON object and a short rationale, never private reasoning.

Layout (prompt version 3b-1, for prompt caching): the system message is identical for every
decision of a variant and holds everything static (instructions, units, a glossary of the
tool-output fields, and the reply schemas); the changing content (tool outputs, the ask)
comes after it in user messages.
"""

from __future__ import annotations

import json
import math
from typing import Any, cast

from pydantic import BaseModel

from agents.schemas import (
    MAX_RATIONALE_CHARS,
    ActionsView,
    CompareResult,
    CompareRow,
    ForecastView,
    ForecastWeek,
    HazardView,
    HistoryDay,
    HistoryDecision,
    ImportOptionView,
    ObservationView,
    PendingImportView,
    RepairOption,
    RepairView,
    RestrictionOption,
)

COMMON = f"""You manage a city water system for a fixed-length episode. Units: water in ML \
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
other text. Write the decision fields first and the rationale last. rationale: one or two \
sentences, under {MAX_RATIONALE_CHARS} characters."""

_D_TEXT = """You can test plans in a simulator before committing. Each forecast sample you \
simulate a plan on costs one rollout from this decision's rollout budget. You choose how many \
samples each plan gets (1 to n_samples_max): screen many plans cheaply or test a few \
carefully. The no-change baseline is always simulated too, on as many samples as your \
least-sampled plan. Every plan sees the same sampled futures, so comparisons are paired. After \
comparing you may commit a simulated plan, or revise once with new plans. You may only commit \
a plan that was simulated in this decision (or the no-change baseline)."""

_B_TEXT = """You have no simulator: choose one plan from the observation, the forecast, the \
available actions and the recent history."""

# Tool outputs each variant reads, in the order the glossary lists them.
_CONTEXT_VIEWS: tuple[type[BaseModel], ...] = (
    ObservationView,
    PendingImportView,
    RepairView,
    ForecastView,
    ForecastWeek,
    HazardView,
    ActionsView,
    RestrictionOption,
    RepairOption,
    ImportOptionView,
    HistoryDay,
    HistoryDecision,
)
_D_VIEWS: tuple[type[BaseModel], ...] = (*_CONTEXT_VIEWS, CompareResult, CompareRow)


def schema_json(model: type[BaseModel]) -> str:
    """Canonical JSON schema of an output model (stable bytes, so it caches)."""
    # Field order is kept (not sorted): it is the order the model writes the reply in, and
    # every reply puts the decision first and the rationale last.
    return json.dumps(model.model_json_schema(), separators=(",", ":"))


def glossary(views: tuple[type[BaseModel], ...]) -> str:
    """One line per described field of the tool outputs: what it means, with its unit."""
    lines = ["Field glossary for the tool outputs (units in brackets):"]
    for view in views:
        for name, info in view.model_fields.items():
            if info.description:
                lines.append(f"- {view.__name__}.{name}: {info.description}")
    return "\n".join(lines)


FORMAT_NOTE = """Tool outputs are compact JSON. A list of records is a table: \
{"columns": [field names], "rows": [[values in column order], ...]}; an empty cell is null. \
Outside tables, fields whose value is null are omitted. Numbers are rounded. The reply \
schema for each request is supplied with the request."""


def _system(text: str, views: tuple[type[BaseModel], ...]) -> str:
    # The reply schemas are not repeated here: each request carries its own schema as the
    # API's structured-output format (prompt version 3b-3).
    return "\n\n".join([COMMON, text, FORMAT_NOTE, glossary(views)])


SYSTEM_D = _system(_D_TEXT, _D_VIEWS)
SYSTEM_B = _system(_B_TEXT, _CONTEXT_VIEWS)


def compact(value: Any, digits: int) -> Any:
    """The prompt form of a JSON value: floats rounded to ``digits`` significant digits
    (whole values written as integers), lists of two or more records as column tables (cells
    keep nulls), and null fields of other records omitted. ``expand`` inverts the table
    form; rounding and omitted nulls are not inverted."""
    if isinstance(value, bool) or value is None or isinstance(value, int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return value
        rounded = float(f"{value:.{digits}g}")
        return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded
    if isinstance(value, list):
        items = cast(list[Any], value)
        if len(items) >= 2 and all(isinstance(r, dict) for r in items):
            records = cast(list[dict[str, Any]], items)
            columns: list[str] = []
            for r in records:
                columns += [k for k in r if k not in columns]
            return {
                "columns": columns,
                "rows": [[compact(r.get(c), digits) for c in columns] for r in records],
            }
        return [compact(v, digits) for v in items]
    if isinstance(value, dict):
        record = cast(dict[str, Any], value)
        return {k: compact(v, digits) for k, v in record.items() if v is not None}
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def expand(value: Any) -> Any:
    """Undo the table form of ``compact`` (for code that reads prompts, e.g. the mock)."""
    if isinstance(value, dict):
        record = cast(dict[str, Any], value)
        if set(record) == {"columns", "rows"}:
            columns = cast(list[str], record["columns"])
            rows = cast(list[list[Any]], record["rows"])
            return [{c: expand(v) for c, v in zip(columns, row, strict=True)} for row in rows]
        return {k: expand(v) for k, v in record.items()}
    if isinstance(value, list):
        return [expand(v) for v in cast(list[Any], value)]
    return value


def section(name: str, data: BaseModel, digits: int) -> str:
    """A tool output as a named compact JSON block (what the LLM reads and the mock parses)."""
    body = json.dumps(compact(data.model_dump(mode="json"), digits), separators=(",", ":"))
    return f"## {name}\n```json\n{body}\n```"


def context_message(sections: list[str], ask: str, output: type[BaseModel]) -> str:
    """Changing content: tool outputs, then the ask, then which reply schema to use (the
    schemas themselves are in the static system message)."""
    return "\n\n".join(
        [*sections, ask, f"Reply with one JSON object for schema {output.__name__}."]
    )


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
RETRY_TOO_LONG = (
    "Your reply was too long ({error}). Reply again with one short JSON object; rationale: "
    f"one or two sentences, under {MAX_RATIONALE_CHARS} characters."
)
