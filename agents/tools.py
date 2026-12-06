"""The tool registry (SPEC.md v0.3 §8.1): one implementation of every planner tool.

The in-process planner (and, in Phase 3c, the MCP server) call tools through
``ToolRegistry.call``. A registry serves **one decision**: it is built from a
``DecisionContext`` that holds only planner-side data (the observation, the agent's planning
and forecast models, the shared forecast samples, public config), so no tool can reach hidden
world state. The registry enforces the per-variant tool set, a call limit, the rollout
budget (shared with Variant C's size, charged per sample) and plan-space validity.

Tools never raise on bad input: they return a ``ToolError`` the LLM can read.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from agents.schemas import (
    ActionsView,
    CommitRequest,
    CommitResult,
    CompareRequest,
    CompareResult,
    CompareRow,
    Empty,
    ForecastView,
    ForecastWeek,
    HazardView,
    HistoryDay,
    HistoryDecision,
    HistoryRequest,
    HistoryResult,
    ImportOptionView,
    ObservationView,
    PendingImportView,
    PlanSpec,
    RepairOption,
    RepairView,
    RestrictionOption,
    SimulateRequest,
    SimulateResult,
    ToolCallRecord,
    ToolError,
    ToolErrorCode,
)
from counterfactual.branches import BranchManager, Plan, RolloutBudget
from counterfactual.evaluate import Objective, Terms, mean_terms
from counterfactual.snapshots import take_snapshot
from simulation.config import EMERGENCY_REPAIR_ID, PlanLibraryConfig, WorldConfig
from simulation.forecast import Forecast, ForecastModel, observed_demand_index
from simulation.mismatch import PlanningModel
from simulation.replan import Policy, ReplanRule
from simulation.state import Observation
from telemetry import tracing

TOOL_NAMES = (
    "observe_world",
    "get_forecast",
    "list_actions",
    "simulate_plan",
    "compare_plans",
    "get_history",
    "propose_commit",
)
SIMULATION_TOOLS = frozenset({"simulate_plan", "compare_plans"})
VARIANT_TOOLS: dict[str, frozenset[str]] = {
    "B": frozenset(TOOL_NAMES) - SIMULATION_TOOLS,
    "D": frozenset(TOOL_NAMES),
}
# Each tool's request and success-output models (a call may instead return a ToolError).
# The registry dispatches on the request models; the MCP server publishes both as schemas.
TOOL_IO: dict[str, tuple[type[BaseModel], type[BaseModel]]] = {
    "observe_world": (Empty, ObservationView),
    "get_forecast": (Empty, ForecastView),
    "list_actions": (Empty, ActionsView),
    "simulate_plan": (SimulateRequest, SimulateResult),
    "compare_plans": (CompareRequest, CompareResult),
    "get_history": (HistoryRequest, HistoryResult),
    "propose_commit": (CommitRequest, CommitResult),
}
HAZARD_NOTE = (
    "Public hazard model, the same in every situation: forecast samples may include a "
    "network failure or a demand spike starting on any day with these probabilities."
)
COMPARE_NOTE = (
    "Lower is better. Ranked by mean_shared: the same sampled futures for every plan, so "
    "differences are paired. diff_vs_best +- diff_se is the gap to rank 1."
)


# --------------------------------------------------------------------------- plan space


def plan_from_spec(spec: PlanSpec, library: PlanLibraryConfig) -> Plan:
    """Map a ``PlanSpec`` onto C's ``Plan``; raises ``ValueError`` if outside the library."""
    if spec.restriction not in library.restriction_levels:
        raise ValueError(f"restriction {spec.restriction} is not offered")
    if spec.repair is not None and not library.include_repairs:
        raise ValueError("repairs are not part of the plan space")
    volume: float | None = None
    days: int | None = None
    if spec.import_option is not None:
        if spec.import_option >= len(library.imports):
            raise ValueError(f"import_option {spec.import_option} does not exist")
        opt = library.imports[spec.import_option]
        volume, days = opt.volume_ml, opt.days
    return Plan(
        restriction=spec.restriction,
        repair=spec.repair,
        import_volume_ml=volume,
        import_days=days,
    )


def plan_from_id(plan_id: str, library: PlanLibraryConfig) -> Plan:
    """Parse a canonical plan id (``r{level}|{repair or -}|{volume}ml/{days}d or -``)."""
    parts = plan_id.split("|")
    if len(parts) != 3 or not parts[0].startswith("r") or not parts[0][1:].isdigit():
        raise ValueError(f"malformed plan id {plan_id!r}")
    repair = None if parts[1] == "-" else parts[1]
    option: int | None = None
    if parts[2] != "-":
        matches = [
            i for i, o in enumerate(library.imports) if f"{o.volume_ml:g}ml/{o.days}d" == parts[2]
        ]
        if not matches:
            raise ValueError(f"unknown import in plan id {plan_id!r}")
        option = matches[0]
    # model_validate checks the level is 0-3 (a ValidationError is a ValueError).
    spec = PlanSpec.model_validate(
        {"restriction": int(parts[0][1:]), "repair": repair, "import_option": option}
    )
    plan = plan_from_spec(spec, library)
    if plan.plan_id != plan_id:
        raise ValueError(f"non-canonical plan id {plan_id!r}")
    return plan


# --------------------------------------------------------------------------- context


@dataclass(frozen=True)
class DecisionContext:
    """Everything a decision's tools may read. Planner-side only: no world state."""

    obs: Observation
    history: tuple[Observation, ...]  # earlier daily observations, oldest first
    past_decisions: tuple[HistoryDecision, ...]
    planning_model: PlanningModel
    forecast_model: ForecastModel
    forecast: Forecast  # the shared samples (common random numbers with Variant C)
    objective: Objective
    world: WorldConfig  # public config
    library: PlanLibraryConfig
    rollout_budget: int
    n_samples_max: int
    base_policy: Policy | None
    replan: ReplanRule | None
    config_hash: str  # branch provenance only; never shown to the LLM
    score_decimals: int  # display precision of scores in compare_plans (decimal places)
    ml_decimals: int  # display precision of water volumes in compare_plans (decimal places)


@dataclass
class _PlanResults:
    scores: list[float] = field(default_factory=lambda: [])
    terms: list[Terms] = field(default_factory=lambda: [])


class ToolRegistry:
    def __init__(
        self,
        ctx: DecisionContext,
        allowed: frozenset[str],
        max_calls: int,
        require_simulated_commit: bool,
    ) -> None:
        self.ctx = ctx
        self.allowed = allowed
        self.max_calls = max_calls
        self.require_simulated_commit = require_simulated_commit
        self.budget = RolloutBudget(ctx.rollout_budget)
        self._mgr = BranchManager(
            take_snapshot(ctx.obs),
            ctx.planning_model,
            ctx.forecast,
            ctx.objective,
            self.budget,
            ctx.config_hash,
            ctx.base_policy,
            ctx.replan,
        )
        self._results: dict[str, _PlanResults] = {}
        self.calls: list[ToolCallRecord] = []
        self.committed: Plan | None = None
        self.baseline = Plan(restriction=ctx.obs.restriction)
        handlers: dict[str, Callable[[Any], BaseModel]] = {
            "observe_world": lambda _r: self._observe_world(),
            "get_forecast": lambda _r: self._get_forecast(),
            "list_actions": lambda _r: self._list_actions(),
            "simulate_plan": self._simulate_plan,
            "compare_plans": self._compare_plans,
            "get_history": self._get_history,
            "propose_commit": self._propose_commit,
        }
        self._dispatch: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel]]] = {
            name: (TOOL_IO[name][0], fn) for name, fn in handlers.items()
        }

    # ------------------------------------------------------------------ entry point

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> BaseModel:
        """Validate, authorize, run and log one tool call. Returns the output or a ToolError.

        Traced as an ``execute_tool`` span (no-op unless tracing is configured)."""
        with tracing.tool_span(name) as span:
            before = self.budget.used
            out = self._call(name, dict(args or {}))
            err = out.code if isinstance(out, ToolError) else None
            record = ToolCallRecord(
                name=name,
                ok=err is None,
                error_code=err,
                rollouts_charged=self.budget.used - before,
            )
            self.calls.append(record)
            span.set_attributes(
                {
                    "butterfly.tool.ok": record.ok,
                    "butterfly.rollouts.charged": record.rollouts_charged,
                    "butterfly.tool.call_index": len(self.calls) - 1,
                }
            )
            if err is not None:
                span.set_attribute("butterfly.tool.error_code", err)
        return out

    def _call(self, name: str, args: dict[str, Any]) -> BaseModel:
        if name not in self._dispatch:
            return ToolError(tool=name, code="unknown_tool", message=f"no tool named {name!r}")
        if name not in self.allowed:
            return ToolError(tool=name, code="not_allowed", message=f"{name} is not available")
        if len(self.calls) >= self.max_calls:
            return ToolError(tool=name, code="call_limit", message="tool call limit reached")
        model, fn = self._dispatch[name]
        try:
            request = model.model_validate(args)
        except ValidationError as exc:
            return ToolError(tool=name, code="invalid_input", message=_first_error(exc))
        return fn(request)

    # ------------------------------------------------------------------ helpers

    def plan_error(self, plan: Plan) -> str | None:
        """Why ``plan`` is outside the plan space or infeasible now, or None."""
        obs = self.ctx.obs
        if plan.repair is not None and not any(
            r.id == plan.repair and r.status == "available" for r in obs.repairs
        ):
            return f"repair {plan.repair!r} is not available now"
        return self._mgr.infeasibility(plan)  # the same check Variant C applies to its library

    def simulated_ids(self) -> list[str]:
        """Plans simulated in this decision, in first-simulated order."""
        return list(self._results)

    def simulated(self, plan_id: str) -> int:
        """Samples ``plan_id`` has been evaluated on in this decision."""
        res = self._results.get(plan_id)
        return len(res.scores) if res else 0

    def _tool_error(self, name: str, code: ToolErrorCode, message: str) -> ToolError:
        return ToolError(tool=name, code=code, message=message)

    # ------------------------------------------------------------------ tools

    def _observe_world(self) -> ObservationView:
        obs = self.ctx.obs
        delivered = (
            math.fsum(obs.prev_metered_delivery_ml)
            if obs.prev_metered_delivery_ml is not None
            else None
        )
        return ObservationView(
            day=obs.day,
            days_remaining=self.ctx.world.episode_days - obs.day,
            storage_ml=obs.storage_ml,
            capacity_ml=obs.capacity_ml,
            storage_pct_of_capacity=100.0 * obs.storage_frac,
            restriction_level=obs.restriction,
            budget_usd=obs.budget_usd,
            spent_usd=obs.spend_usd,
            satisfaction=obs.satisfaction,
            network_failure_active=obs.failure_active,
            network_failure_day=obs.failure_day,
            prev_day_inflow_ml=obs.prev_inflow_obs_ml,
            prev_day_delivered_ml=delivered,
            prev_day_demand_index=observed_demand_index(obs, self.ctx.forecast_model),
            repairs=[
                RepairView(id=r.id, status=r.status, start_day=r.start_day) for r in obs.repairs
            ],
            pending_imports=[
                PendingImportView(
                    first_day=i.start_day, last_day=i.end_day - 1, ml_per_day=i.ml_per_day
                )
                for i in obs.imports
            ],
        )

    def _get_forecast(self) -> ForecastView:
        fc = self.ctx.forecast
        inflow = np.asarray(fc.inflow_ml)
        demand = np.asarray(fc.demand_mult)
        horizon = inflow.shape[1]
        weeks: list[ForecastWeek] = []
        for w, start in enumerate(range(0, horizon, 7)):
            end = min(start + 7, horizon)
            iw = inflow[:, start:end].mean(axis=1)
            dw = demand[:, start:end].mean(axis=1)
            ip = np.percentile(iw, [10, 50, 90])
            dp = np.percentile(dw, [10, 50, 90])
            weeks.append(
                ForecastWeek(
                    week=w + 1,
                    first_day=fc.day + start,
                    last_day=fc.day + end - 1,
                    inflow_ml_per_day_p10=float(ip[0]),
                    inflow_ml_per_day_p50=float(ip[1]),
                    inflow_ml_per_day_p90=float(ip[2]),
                    demand_index_p10=float(dp[0]),
                    demand_index_p50=float(dp[1]),
                    demand_index_p90=float(dp[2]),
                )
            )
        h = self.ctx.world.forecast.hazards
        return ForecastView(
            horizon_days=horizon,
            n_samples=inflow.shape[0],
            weeks=weeks,
            hazards=HazardView(
                network_failure_daily_prob=h.pipe_failure_daily_prob,
                demand_spike_onset_daily_prob=h.surge_onset_daily_prob,
                note=HAZARD_NOTE,
            ),
        )

    def _list_actions(self) -> ActionsView:
        ctx, obs = self.ctx, self.ctx.obs
        params = ctx.planning_model.params
        world = ctx.world
        by_id = {r.id: r for r in world.repairs}
        repairs: list[RepairOption] = []
        for r in obs.repairs:
            if r.id == EMERGENCY_REPAIR_ID:
                cost, reduction, duration = (
                    world.emergency_repair.cost_usd,
                    None,
                    world.emergency_repair.duration_days,
                )
            else:
                cfg = by_id[r.id]
                cost, reduction, duration = (
                    cfg.cost_usd,
                    100.0 * cfg.leakage_reduction,
                    cfg.duration_days,
                )
            reason = (
                self.plan_error(Plan(restriction=obs.restriction, repair=r.id))
                if r.status == "available"
                else f"repair is {r.status}"
            )
            repairs.append(
                RepairOption(
                    id=r.id,
                    status=r.status,
                    cost_usd=cost,
                    leakage_reduction_pct_points=reduction,
                    nominal_duration_days=duration,
                    feasible_now=reason is None,
                    reason=reason,
                )
            )
        imports: list[ImportOptionView] = []
        for i, opt in enumerate(ctx.library.imports):
            reason = self.plan_error(
                Plan(
                    restriction=obs.restriction,
                    import_volume_ml=opt.volume_ml,
                    import_days=opt.days,
                )
            )
            imports.append(
                ImportOptionView(
                    index=i,
                    volume_ml=opt.volume_ml,
                    days=opt.days,
                    ml_per_day=opt.volume_ml / opt.days,
                    cost_usd=opt.volume_ml * world.imports.cost_usd_per_ml
                    + world.imports.order_fee_usd,
                    lead_time_days=world.imports.lead_time_days,
                    feasible_now=reason is None,
                    reason=reason,
                )
            )
        return ActionsView(
            current_restriction=obs.restriction,
            baseline_plan_id=self.baseline.plan_id,
            restriction_levels=[
                RestrictionOption(
                    level=lv,
                    discretionary_use_cut_pct=100.0 * params.restriction_elasticity * lv / 3.0,
                )
                for lv in ctx.library.restriction_levels
            ],
            repairs=repairs,
            import_options=imports,
            budget_usd=obs.budget_usd,
            active_repairs=sum(1 for r in obs.repairs if r.status == "in_progress"),
            max_concurrent_repairs=world.repairs_max_concurrent,
            rollout_budget_total=ctx.rollout_budget,
            rollout_budget_remaining=self.budget.remaining or 0,
            n_samples_max=ctx.n_samples_max,
        )

    def _simulate_plan(self, req: SimulateRequest) -> BaseModel:
        name = "simulate_plan"
        try:
            plan = plan_from_spec(req.plan, self.ctx.library)
        except ValueError as exc:
            return self._tool_error(name, "invalid_plan", str(exc))
        if (why := self.plan_error(plan)) is not None:
            return self._tool_error(name, "invalid_plan", why)
        if req.n_samples > self.ctx.n_samples_max:
            return self._tool_error(
                name, "invalid_input", f"n_samples must be <= {self.ctx.n_samples_max}"
            )
        have = self.simulated(plan.plan_id)
        extra = max(0, req.n_samples - have)
        remaining = self.budget.remaining or 0
        if extra > remaining:
            return self._tool_error(
                name,
                "budget_exhausted",
                f"needs {extra} rollouts, {remaining} remain; nothing was charged",
            )
        res = self._results.setdefault(plan.plan_id, _PlanResults())
        if extra:
            for b in self._mgr.simulate(plan, range(have, have + extra)):
                res.scores.append(b.score)
                res.terms.append(b.terms)
        return self._summary(plan.plan_id, extra)

    def _summary(self, plan_id: str, charged: int) -> SimulateResult:
        res = self._results[plan_id]
        t = mean_terms(res.terms)
        return SimulateResult(
            plan_id=plan_id,
            n_samples=len(res.scores),
            rollouts_charged=charged,
            rollouts_remaining=self.budget.remaining or 0,
            mean_score=statistics.fmean(res.scores),
            p90_score=float(np.percentile(np.asarray(res.scores), 90)),
            mean_unmet_essential_ml=t.unmet_essential_ml,
            mean_unmet_discretionary_ml=t.unmet_discretionary_ml,
            mean_restriction_curtailed_ml=t.curtailed_discretionary_ml,
            mean_spend_usd=t.spend_usd,
            mean_severe_shortage_days=t.severe_shortage_days,
            mean_end_reserve_deficit_ml=t.terminal_reserve_deficit_ml,
        )

    def _compare_plans(self, req: CompareRequest) -> BaseModel:
        """Head-to-head table of the requested plans on the samples they all share.

        With common random numbers, sample i is the same future for every plan, so ranking on
        the shared samples is a paired comparison; all-sample means of unequal sample sets
        are not comparable (they are shown, not ranked on).
        """
        missing = [p for p in req.plan_ids if self.simulated(p) == 0]
        if missing:
            return self._tool_error(
                "compare_plans", "unknown_plan", f"not simulated in this decision: {missing}"
            )
        ids = list(dict.fromkeys(req.plan_ids))  # de-duplicate, keep order
        n = min(self.simulated(p) for p in ids)
        shared = {p: self._results[p].scores[:n] for p in ids}
        order = sorted(ids, key=lambda p: (statistics.fmean(shared[p]), p))
        best = shared[order[0]]
        sd, md = self.ctx.score_decimals, self.ctx.ml_decimals
        rows: list[CompareRow] = []
        for rank, pid in enumerate(order, start=1):
            res = self._results[pid]
            diffs = [a - b for a, b in zip(shared[pid], best, strict=True)]
            se = statistics.stdev(diffs) / math.sqrt(n) if rank > 1 and n >= 2 else None
            t = mean_terms(res.terms[:n])
            rows.append(
                CompareRow(
                    rank=rank,
                    plan_id=pid,
                    n=len(res.scores),
                    mean_shared=round(statistics.fmean(shared[pid]), sd),
                    mean_all=round(statistics.fmean(res.scores), sd),
                    p90_shared=round(float(np.percentile(np.asarray(shared[pid]), 90)), sd),
                    diff_vs_best=round(statistics.fmean(diffs), sd),
                    diff_se=None if se is None else round(se, sd),
                    unmet_essential_ml=round(t.unmet_essential_ml, md),
                    spend_usd=round(t.spend_usd),
                )
            )
        return CompareResult(
            baseline_plan_id=self.baseline.plan_id,
            shared_samples=n,
            rows=rows,
            note=COMPARE_NOTE,
        )

    def _get_history(self, req: HistoryRequest) -> HistoryResult:
        day = self.ctx.obs.day
        window = [o for o in self.ctx.history if day - req.days <= o.day < day]
        return HistoryResult(
            days=[
                HistoryDay(
                    day=o.day,
                    storage_ml=o.storage_ml,
                    restriction_level=o.restriction,
                    prev_day_inflow_ml=o.prev_inflow_obs_ml,
                    prev_day_delivered_ml=(
                        math.fsum(o.prev_metered_delivery_ml)
                        if o.prev_metered_delivery_ml is not None
                        else None
                    ),
                )
                for o in window
            ],
            decisions=[d for d in self.ctx.past_decisions if d.day >= day - req.days],
        )

    def _propose_commit(self, req: CommitRequest) -> BaseModel:
        name = "propose_commit"
        if self.committed is not None:
            return self._tool_error(name, "already_committed", "a plan was already committed")
        try:
            plan = plan_from_id(req.plan_id, self.ctx.library)
        except ValueError as exc:
            return CommitResult(plan_id=req.plan_id, accepted=False, reason=str(exc))
        if (
            self.require_simulated_commit
            and plan.plan_id != self.baseline.plan_id
            and self.simulated(plan.plan_id) == 0
        ):
            return CommitResult(
                plan_id=plan.plan_id, accepted=False, reason="plan was not simulated"
            )
        if (why := self.plan_error(plan)) is not None:
            return CommitResult(plan_id=plan.plan_id, accepted=False, reason=why)
        self.committed = plan
        return CommitResult(plan_id=plan.plan_id, accepted=True, reason=None)


def _first_error(exc: ValidationError) -> str:
    e = exc.errors()[0]
    loc = ".".join(str(x) for x in e["loc"])
    return f"{loc}: {e['msg']}" if loc else str(e["msg"])


def tool_output_json(out: BaseModel) -> str:
    """Canonical JSON of a tool output (what the LLM and logs see)."""
    return out.model_dump_json()


def tool_names(variant: str) -> Sequence[str]:
    return [n for n in TOOL_NAMES if n in VARIANT_TOOLS[variant]]
