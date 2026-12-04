"""Plans, branches and the rollout budget (SPEC.md §7).

Every branch of a decision is simulated from the same snapshot on the same forecast
samples (common random numbers): sample ``i`` is the identical inflow/demand path for every
plan. The manager charges each rollout to a budget and refuses to exceed it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from counterfactual.evaluate import Terms, objective, terms_from_records
from counterfactual.snapshots import Snapshot
from simulation.actions import (
    Action,
    OrderImport,
    Rejected,
    SetRestriction,
    StartRepair,
    apply_action,
)
from simulation.config import ObjectiveWeights
from simulation.forecast import Forecast
from simulation.mismatch import PlanningModel, belief_state
from simulation.rollout import rollout
from simulation.state import state_hash


class Plan(BaseModel):
    """A structured policy held over the horizon; its actions apply on the decision day."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    restriction: int = Field(ge=0, le=3)
    repair: str | None = None
    import_volume_ml: float | None = Field(default=None, gt=0)
    import_days: int | None = Field(default=None, ge=1)

    @property
    def plan_id(self) -> str:
        imp = f"{self.import_volume_ml:g}ml/{self.import_days}d" if self.import_volume_ml else "-"
        return f"r{self.restriction}|{self.repair or '-'}|{imp}"

    def actions(self) -> list[Action]:
        acts: list[Action] = [SetRestriction(level=self.restriction)]
        if self.repair is not None:
            acts.append(StartRepair(project_id=self.repair))
        if self.import_volume_ml is not None and self.import_days is not None:
            acts.append(OrderImport(volume_ml=self.import_volume_ml, days=self.import_days))
        return acts


class BudgetExceededError(RuntimeError):
    pass


class RolloutBudget:
    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int | None:
        return None if self.limit is None else self.limit - self.used

    def charge(self, n: int) -> None:
        if self.limit is not None and self.used + n > self.limit:
            raise BudgetExceededError(f"{self.used} + {n} rollouts exceeds budget {self.limit}")
        self.used += n


@dataclass(frozen=True, slots=True)
class Branch:
    branch_id: str
    parent_snapshot_id: str
    plan_id: str
    sample_index: int
    forecast_day: int
    forecast_sample_hash: str
    model_hash: str
    config_hash: str
    terms: Terms
    score: float
    violations: int


class BranchManager:
    """Runs isolated planning-model rollouts of plans from one snapshot."""

    def __init__(
        self,
        snapshot: Snapshot,
        model: PlanningModel,
        forecast: Forecast,
        weights: ObjectiveWeights,
        scale: Terms,
        severe_storage_frac: float,
        budget: RolloutBudget,
        config_hash: str,
    ) -> None:
        self.snapshot = snapshot
        self._model = model
        self._forecast = forecast
        self._weights = weights
        self._scale = scale
        self._severe = severe_storage_frac
        self.budget = budget
        self._config_hash = config_hash
        self._model_hash = state_hash(model)[:16]
        self._sample_hashes = tuple(
            state_hash((inf, dem))[:16]
            for inf, dem in zip(forecast.inflow_ml, forecast.demand_mult, strict=True)
        )
        self.branches: list[Branch] = []

    @property
    def n_samples(self) -> int:
        return len(self._forecast.inflow_ml)

    def infeasibility(self, plan: Plan) -> str | None:
        """Why ``plan`` would be rejected now (budget, availability, caps), or None."""
        state = belief_state(self.snapshot.obs, self._model)
        for action in plan.actions():
            result = apply_action(state, action, self._model.params)
            if isinstance(result, Rejected):
                return result.reason
            state = result.state
        return None

    def simulate(self, plan: Plan, sample_indices: Sequence[int]) -> list[Branch]:
        """Roll ``plan`` out on the given forecast samples; charges one rollout per sample."""
        self.budget.charge(len(sample_indices))
        obs = self.snapshot.obs
        out: list[Branch] = []
        for i in sample_indices:
            result = rollout(
                obs,
                self._model,
                self._forecast.inflow_ml[i],
                self._forecast.demand_mult[i],
                {0: plan.actions()},
            )
            terms = terms_from_records(
                result.records,
                result.final_state.spend_usd - obs.spend_usd,
                obs.capacity_ml,
                self._severe,
            )
            branch = Branch(
                branch_id=f"{self.snapshot.snapshot_id}/{plan.plan_id}/s{i}",
                parent_snapshot_id=self.snapshot.snapshot_id,
                plan_id=plan.plan_id,
                sample_index=i,
                forecast_day=self._forecast.day,
                forecast_sample_hash=self._sample_hashes[i],
                model_hash=self._model_hash,
                config_hash=self._config_hash,
                terms=terms,
                score=objective(terms, self._weights, self._scale),
                violations=len(result.rejections),
            )
            out.append(branch)
        self.branches.extend(out)
        return out
