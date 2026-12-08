"""Replay file schema, version 1 (SPEC.md §10): what the static site reads, one file per episode.

The file has five top-level sections, each with one job:

- ``meta``: which episode this is and where it came from (run, commit, seeds, score).
- ``actual``: what **actually happened** in the simulated world, day by day, and every decision
  with the world gate's verdict. Also what the planner observed each day (noisy).
- ``decisions[].candidates``: **hypothetical** futures. Each candidate plan's rollouts under the
  planner's own (possibly wrong) model of the world, on the shared forecast samples. These never
  happened; the site must draw them apart from ``actual``.
- ``agent``: for LLM variants (B, D), what the agent did at each decision (rationale, evidence,
  tool calls, model calls, transcript). Nothing else.
- ``hidden_truth``: world data the planner never had (true parameters, the mismatch draw, true
  event timing). For human viewers only, kept in its own section so it is never mixed into what
  the planner saw.

Units: water in megalitres (ML), money in dollars (USD), time in days (day 0 = first day).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

REPLAY_VERSION = 1


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# --------------------------------------------------------------------------- meta


class Meta(_M):
    run_id: str
    variant: Literal["A", "A+", "B", "C", "C*", "D"]
    arm: str  # model label for B/D, "-" for local policies
    family: str
    mismatch: str
    seed: int
    rollout_budget: int
    config_hash: str
    decision_config_hash: str | None  # B/D only
    run_git_commit: str | None  # the commit the episode was run from
    exporter_git_commit: str | None  # the commit this file was exported with
    exporter_git_dirty: bool
    raw_score: float  # objective score, lower is better; reproduced exactly on export
    terms: dict[str, float]  # objective terms behind raw_score
    episode_days: int
    planning_horizon_days: int
    capacity_ml: float
    initial_budget_usd: float
    district_ids: list[str]
    repair_ids: list[str]


# --------------------------------------------------------------------------- actual history


class ActualDay(_M):
    """One day as it truly happened (world side)."""

    day: int
    storage_ml: float  # end of day
    observed_storage_ml: float  # what the planner saw at the start of the day (noisy)
    inflow_ml: float
    demand_essential_ml: list[float]  # per district
    demand_discretionary_ml: list[float]
    served_essential_ml: list[float]
    served_discretionary_ml: list[float]
    unmet_essential_ml: float
    unmet_discretionary_ml: float
    curtailed_discretionary_ml: float
    import_received_ml: float
    restriction: int
    satisfaction: float
    budget_usd: float  # remaining at end of day
    spend_usd: float  # cumulative
    failure_event: bool
    repairs_completed: list[str]


class Alert(_M):
    """A notable event, derived from the actual history for the World page."""

    day: int
    kind: Literal["failure", "repair_done", "essential_shortfall", "gate_rejected"]
    message: str


class Actual(_M):
    days: list[ActualDay]
    alerts: list[Alert]


# --------------------------------------------------------------------------- decisions


class SampleFuture(_M):
    """One hypothetical rollout: one plan on one shared forecast sample (planner's model)."""

    sample_index: int
    score: float
    days: list[int]
    storage_ml: list[float]
    unmet_essential_ml: list[float]
    spend_usd: list[float]  # cumulative over the rollout, from the decision day
    handover_day: int | None  # day the base policy took over from the plan, if it did


class Candidate(_M):
    plan_id: str
    chosen: bool
    n_samples: int
    mean_score: float
    p10_score: float
    p90_score: float
    samples: list[SampleFuture]


class Decision(_M):
    day: int
    reason: str  # why the replan fired
    actions: list[dict[str, object]]
    outcomes: list[str]  # per action: "applied" or "rejected: <reason>"
    gate_accepted: bool
    chosen_plan_id: str | None  # None when the actions are not a simulated plan
    rollouts_used: int
    candidates: list[Candidate]  # hypothetical; empty for A, A+, B and fallbacks


# --------------------------------------------------------------------------- agent console


class ToolCall(_M):
    name: str
    ok: bool
    error_code: str | None
    rollouts_charged: int


class ModelCall(_M):
    stage: str
    valid: bool
    error: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    latency_s: float | None  # as measured in the original run
    cost_usd: float  # as billed in the original run
    stop_reason: str | None


class Message(_M):
    role: Literal["user", "assistant"]
    content: str


class AgentDecision(_M):
    day: int
    source: Literal["llm", "fallback"]
    plan_id: str | None
    rationale: str | None
    evidence: list[str]
    retries: int
    fallback_reason: str | None
    rollouts_used: int
    rollout_budget: int
    tool_calls: list[ToolCall]
    model_calls: list[ModelCall]
    # The system prompt is stored once in Agent.system_prompt and left out here.
    transcript: list[Message]


class Agent(_M):
    model: str
    prompt_version: str
    system_prompt: str | None
    decisions: list[AgentDecision]


# --------------------------------------------------------------------------- hidden truth


class HiddenTruth(_M):
    notice: str
    mismatch: dict[str, object]  # the drawn planning-model errors
    true_params: dict[str, object]
    planning_model_params: dict[str, object]  # what the planner believed instead
    surge: dict[str, object] | None
    failure: dict[str, object] | None
    true_inflow_ml: list[float]
    true_demand_multiplier: list[float]


HIDDEN_NOTICE = (
    "Hidden world data: never shown to the planner (not in observations, tools or prompts). "
    "Shown here only so human viewers can see why plans worked or failed."
)


class ReplayEpisode(_M):
    replay_version: Literal[1] = Field(default=REPLAY_VERSION)
    meta: Meta
    actual: Actual
    decisions: list[Decision]
    agent: Agent | None
    hidden_truth: HiddenTruth


# --------------------------------------------------------------------------- web (slim) form
#
# What the site loads: the same episode with each candidate's samples summarized as per-day
# quantile bands plus a few example paths. Built only from a full export (replay.web), which
# stays on disk for the exactness checks.

WEB_VERSION = 1


class Band(_M):
    """Per-day quantiles across a candidate's samples (levels in WebEpisode.band_quantiles)."""

    lo: list[float]
    mid: list[float]
    hi: list[float]


class Bands(_M):
    storage_ml: Band
    unmet_essential_ml: Band
    spend_usd: Band  # cumulative from the decision day


class WebSample(_M):
    """An example hypothetical path; days run from WebCandidate.first_day, one per entry."""

    sample_index: int
    score: float
    storage_ml: list[float]
    unmet_essential_ml: list[float]
    spend_usd: list[float]
    handover_day: int | None


class WebCandidate(_M):
    plan_id: str
    chosen: bool
    n_samples: int
    mean_score: float
    p10_score: float
    p90_score: float
    first_day: int  # day of the first entry in every band and example (the decision day)
    # None when the plan has no more samples than examples: the examples are then all of them.
    bands: Bands | None
    examples: list[WebSample]  # the lowest sample indexes: the same futures for every plan


class WebDecision(_M):
    day: int
    reason: str
    actions: list[dict[str, object]]
    outcomes: list[str]
    gate_accepted: bool
    chosen_plan_id: str | None
    rollouts_used: int
    candidates: list[WebCandidate]  # hypothetical


class WebEpisode(_M):
    replay_version: Literal[1] = Field(default=REPLAY_VERSION)
    web_version: Literal[1] = Field(default=WEB_VERSION)
    band_quantiles: tuple[float, float, float]  # lo, mid, hi
    meta: Meta
    actual: Actual
    decisions: list[WebDecision]
    agent: Agent | None
    hidden_truth: HiddenTruth
