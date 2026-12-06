"""Pydantic schemas for tool inputs/outputs, LLM outputs and decision records (SPEC.md §8).

Units are part of every numeric field name (``_ml``, ``_usd``, ``_days``, ``_pct``) and
description, so an LLM reads them correctly. Names avoid scenario-family identifiers: the
planner must not be able to tell which family it is in (SPEC.md v0.3 §6.6).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# --------------------------------------------------------------------------- plans


class PlanSpec(Strict):
    """A plan in the same space as Variant C's library."""

    # An enum rather than ge/le bounds: structured outputs enforce enums, not numeric bounds.
    restriction: Literal[0, 1, 2, 3] = Field(
        description="water-use restriction level to hold (0 = none, 3 = strongest)"
    )
    repair: str | None = Field(
        default=None, description="id of a repair to start now (status must be available), or null"
    )
    import_option: int | None = Field(
        default=None, ge=0, description="index into import_options from list_actions, or null"
    )


class PlanRequest(PlanSpec):
    """A plan to simulate, with the number of forecast samples to spend on it (Variant D)."""

    n_samples: int = Field(
        ge=1, description="forecast samples to simulate (1 to n_samples_max); 1 rollout each"
    )


# --------------------------------------------------------------------------- LLM outputs

# Part of the reply contract (sent to the model in each schema), hence a schema constant.
# The API does not enforce maxLength; the planner's validation does, and a longer reply is a
# runaway (invalid: one retry, then fallback). Rationale is the last field of every reply.
MAX_RATIONALE_CHARS = 300  # characters
RATIONALE = Field(
    max_length=MAX_RATIONALE_CHARS,
    description=f"one or two sentences, under {MAX_RATIONALE_CHARS} characters, citing evidence",
)


class ProposePlans(Strict):
    """Variant D, first step: candidate plans and how many samples each gets."""

    plans: list[PlanRequest]
    rationale: str = RATIONALE


class DChoice(Strict):
    """Variant D, after comparing: commit a simulated plan, or revise once."""

    action: Literal["commit", "revise"]
    plan_id: str | None = Field(default=None, description="plan to commit (action=commit)")
    plans: list[PlanRequest] | None = Field(
        default=None, description="plans to simulate next (action=revise)"
    )
    evidence: list[str] = Field(
        default_factory=lambda: [], description="plan ids whose results support the choice"
    )
    rationale: str = RATIONALE

    @model_validator(mode="after")
    def _consistent(self) -> DChoice:
        if self.action == "commit" and (self.plan_id is None or self.plans is not None):
            raise ValueError("commit needs plan_id and no plans")
        if self.action == "revise" and (not self.plans or self.plan_id is not None):
            raise ValueError("revise needs plans and no plan_id")
        return self


class DFinalCommit(Strict):
    """Variant D, after the revision: commit one simulated plan."""

    plan_id: str
    evidence: list[str] = Field(default_factory=lambda: [])
    rationale: str = RATIONALE


class BCommit(Strict):
    """Variant B: choose one plan from observations and forecasts (no simulation)."""

    plan: PlanSpec
    rationale: str = RATIONALE


# --------------------------------------------------------------------------- tool I/O


class Empty(Strict):
    pass


class RepairView(Strict):
    id: str
    status: Literal["locked", "available", "in_progress", "done"]
    start_day: int | None = Field(description="day the repair started (day)")


class PendingImportView(Strict):
    first_day: int = Field(description="first arrival day (day)")
    last_day: int = Field(description="last arrival day (day)")
    ml_per_day: float = Field(description="water arriving per day (ML/day)")


class ObservationView(Strict):
    day: int = Field(description="current day (day, 0-based)")
    days_remaining: int = Field(description="days left in the episode, including today (days)")
    storage_ml: float = Field(description="reservoir storage now (ML)")
    capacity_ml: float = Field(description="reservoir capacity (ML)")
    storage_pct_of_capacity: float = Field(description="storage / capacity (%)")
    restriction_level: int = Field(description="restriction level in force (0-3)")
    budget_usd: float = Field(description="remaining budget ($)")
    spent_usd: float = Field(description="spent so far this episode ($)")
    satisfaction: float = Field(description="public satisfaction proxy (0-1)")
    network_failure_active: bool = Field(description="a main has failed and is not yet repaired")
    network_failure_day: int | None = Field(description="day the failure was observed (day)")
    prev_day_inflow_ml: float | None = Field(description="yesterday's measured inflow (ML)")
    prev_day_delivered_ml: float | None = Field(
        description="yesterday's metered deliveries, all districts (ML)"
    )
    prev_day_demand_index: float | None = Field(
        description="metered deliveries / expected demand at the restriction in force "
        "(1.0 = normal; a lower bound when demand was not fully served)"
    )
    repairs: list[RepairView]
    pending_imports: list[PendingImportView]


class ForecastWeek(Strict):
    week: int
    first_day: int = Field(description="(day)")
    last_day: int = Field(description="(day)")
    inflow_ml_per_day_p10: float = Field(description="10th percentile of weekly mean (ML/day)")
    inflow_ml_per_day_p50: float = Field(description="median of weekly mean inflow (ML/day)")
    inflow_ml_per_day_p90: float = Field(description="90th percentile (ML/day)")
    demand_index_p10: float = Field(description="weekly mean demand multiplier, 10th pct")
    demand_index_p50: float = Field(description="weekly mean demand multiplier, median")
    demand_index_p90: float = Field(description="weekly mean demand multiplier, 90th pct")


class HazardView(Strict):
    network_failure_daily_prob: float = Field(description="chance per day a main fails")
    demand_spike_onset_daily_prob: float = Field(description="chance per day a demand spike starts")
    note: str


class ForecastView(Strict):
    horizon_days: int = Field(description="(days)")
    n_samples: int = Field(description="sampled futures behind the quantiles (count)")
    weeks: list[ForecastWeek]
    hazards: HazardView


class RestrictionOption(Strict):
    level: int
    discretionary_use_cut_pct: float = Field(
        description="expected cut in discretionary demand under the planning model (%)"
    )


class RepairOption(Strict):
    id: str
    status: Literal["locked", "available", "in_progress", "done"]
    cost_usd: float = Field(description="($)")
    leakage_reduction_pct_points: float | None = Field(
        description="published cut in leakage (percentage points); null for the emergency "
        "repair, which instead reverses a network failure"
    )
    nominal_duration_days: int = Field(description="(days)")
    feasible_now: bool
    reason: str | None


class ImportOptionView(Strict):
    index: int
    volume_ml: float = Field(description="(ML)")
    days: int = Field(description="delivery window (days)")
    ml_per_day: float = Field(description="(ML/day)")
    cost_usd: float = Field(description="volume cost plus order fee ($)")
    lead_time_days: int = Field(description="(days)")
    feasible_now: bool
    reason: str | None


class ActionsView(Strict):
    current_restriction: int
    baseline_plan_id: str = Field(description="the no-change plan, always evaluated")
    restriction_levels: list[RestrictionOption]
    repairs: list[RepairOption]
    import_options: list[ImportOptionView]
    budget_usd: float = Field(description="($)")
    active_repairs: int
    max_concurrent_repairs: int
    rollout_budget_total: int = Field(description="rollouts available this decision (count)")
    rollout_budget_remaining: int = Field(description="(count)")
    n_samples_max: int = Field(description="forecast samples available per plan (count)")


class SimulateRequest(Strict):
    plan: PlanSpec
    n_samples: int = Field(ge=1)


class SimulateResult(Strict):
    plan_id: str
    n_samples: int = Field(description="samples this plan has been evaluated on (count)")
    rollouts_charged: int = Field(description="charged by this call (count)")
    rollouts_remaining: int = Field(description="(count)")
    mean_score: float = Field(description="objective, lower is better (points)")
    p90_score: float = Field(description="90th-percentile objective: the bad tail (points)")
    mean_unmet_essential_ml: float = Field(description="(ML)")
    mean_unmet_discretionary_ml: float = Field(description="(ML)")
    mean_restriction_curtailed_ml: float = Field(description="(ML)")
    mean_spend_usd: float = Field(description="($)")
    mean_severe_shortage_days: float = Field(description="(days)")
    mean_end_reserve_deficit_ml: float = Field(description="below 25% of capacity at the end (ML)")


class CompareRequest(Strict):
    plan_ids: list[str] = Field(min_length=1)


class CompareRow(Strict):
    """One plan in a head-to-head table. "Shared" = the samples every compared plan has."""

    rank: int
    plan_id: str
    n: int = Field(description="samples this plan has been run on (count)")
    mean_shared: float = Field(description="mean score on shared samples (points; ranks)")
    mean_all: float = Field(description="mean score on all of this plan's samples (points)")
    p90_shared: float = Field(description="90th-percentile score on shared samples (points)")
    diff_vs_best: float = Field(
        description="paired mean score difference to rank 1 on shared samples (points, >= 0)"
    )
    diff_se: float | None = Field(
        description="standard error of diff_vs_best (points); null for rank 1 or 1 sample"
    )
    unmet_essential_ml: float = Field(description="mean essential shortfall, shared (ML)")
    spend_usd: float = Field(description="mean spend, shared samples ($)")


class CompareResult(Strict):
    baseline_plan_id: str
    shared_samples: int = Field(description="samples shared by every compared plan (count)")
    rows: list[CompareRow]
    note: str


class HistoryRequest(Strict):
    days: int = Field(ge=0, le=90)


class HistoryDay(Strict):
    day: int = Field(description="(day)")
    storage_ml: float = Field(description="(ML)")
    restriction_level: int
    prev_day_inflow_ml: float | None = Field(description="(ML)")
    prev_day_delivered_ml: float | None = Field(description="(ML)")


class HistoryDecision(Strict):
    day: int = Field(description="(day)")
    plan_id: str | None
    source: Literal["llm", "fallback"]
    gate_accepted: bool | None = Field(
        description="the world's decision gate accepted the decision (null: not yet applied)"
    )
    gate_reason: str | None = Field(description="why the gate rejected it, if it did")


class HistoryResult(Strict):
    days: list[HistoryDay]
    decisions: list[HistoryDecision]


class CommitRequest(Strict):
    plan_id: str
    rationale: str = Field(max_length=600)


class CommitResult(Strict):
    plan_id: str
    accepted: bool
    reason: str | None


ToolErrorCode = Literal[
    "not_allowed",
    "unknown_tool",
    "invalid_input",
    "invalid_plan",
    "budget_exhausted",
    "unknown_plan",
    "call_limit",
    "already_committed",
    "episode_over",  # MCP session only: the episode has ended (v0.3.3)
]


class ToolError(Strict):
    tool: str
    code: ToolErrorCode
    message: str


# --------------------------------------------------------------------------- records


class AttemptLog(Strict):
    """One HTTP attempt of a hosted LLM call (v0.4): retried attempts are logged too."""

    index: int
    outcome: Literal["ok", "timeout", "connection_error", "http_error"]
    started_s: float  # seconds from the call's start
    latency_s: float
    status: int | None
    request_id: str | None
    retryable: bool
    retry_after_s: float | None
    wait_s: float  # seconds waited after this attempt
    error: str | None  # exception class name


class LLMCallRecord(Strict):
    stage: str
    schema_name: str
    prompt_hash: str
    response_hash: str
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    cached: bool
    valid: bool
    error: str | None
    # Hosted backends only (zero / None for the mock). Thinking content is never recorded:
    # only whether thinking was on and how many tokens it used.
    input_tokens: int = 0  # uncached prompt tokens
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    thinking_on: bool = False
    thinking_tokens: int = 0
    cost_usd: float = 0.0  # billed by this call ($); 0 when served from the response cache
    latency_s: float | None = None  # seconds; None when served from the response cache
    served_model: str | None = None
    stop_reason: str | None = None
    request_id: str | None = None
    # The reply ran too long: cut off at max_tokens, or a rationale over the limit.
    runaway: bool = False
    # Hosted only (v0.4): every HTTP attempt, and the worst-case $ counted for attempts
    # whose billing is unknown (timeouts, dropped connections). latency_s covers them all.
    attempts: list[AttemptLog] = Field(default_factory=lambda: [])
    unconfirmed_usd: float = 0.0


class ToolCallRecord(Strict):
    name: str
    ok: bool
    error_code: str | None
    rollouts_charged: int


class TranscriptMessage(Strict):
    role: Literal["system", "user", "assistant"]
    content: str


class DecisionRecord(Strict):
    day: int
    variant: Literal["B", "D"]
    model: str
    prompt_version: str
    source: Literal["llm", "fallback"]
    plan_id: str | None
    actions: list[dict[str, object]]
    rationale: str | None
    evidence: list[str]
    retries: int
    fallback_reason: str | None
    llm_calls: list[LLMCallRecord]
    tool_calls: list[ToolCallRecord]
    rollouts_used: int
    rollout_budget: int
    transcript: list[TranscriptMessage] | None
    gate_accepted: bool | None = None  # the world gate's verdict, filled in after applying
    gate_reason: str | None = None
