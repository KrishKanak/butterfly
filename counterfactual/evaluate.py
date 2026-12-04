"""Deterministic scoring of simulated outcomes (SPEC.md §9.2).

objective = sum_i weight_i * term_i / scale_i, lower is better. ``scale_i`` is the
Variant A dev-seed mean of term i for the scenario family, floored by config so a term
Variant A never incurs cannot divide by zero. The same function scores 30-day planning
rollouts and full 90-day episodes; only the records differ.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from simulation.config import NormalizerFloors, ObjectiveWeights
from simulation.state import StepRecord

ESSENTIAL_TOL_ML = 1e-9


@dataclass(frozen=True, slots=True)
class Terms:
    unmet_essential_ml: float
    unmet_discretionary_ml: float
    spend_usd: float
    severe_shortage_days: float
    satisfaction_loss: float


def terms_from_records(
    records: Sequence[StepRecord],
    spend_usd: float,
    capacity_ml: float,
    severe_storage_frac: float,
) -> Terms:
    """Outcome terms over ``records``. ``spend_usd`` is the money spent in that window."""
    if not records:
        raise ValueError("cannot score an empty trajectory")
    severe = sum(
        1
        for r in records
        if r.storage_end_ml < severe_storage_frac * capacity_ml
        or r.unmet_essential_ml > ESSENTIAL_TOL_ML
    )
    return Terms(
        unmet_essential_ml=math.fsum(r.unmet_essential_ml for r in records),
        unmet_discretionary_ml=math.fsum(r.unmet_discretionary_ml for r in records),
        spend_usd=spend_usd,
        severe_shortage_days=float(severe),
        satisfaction_loss=1.0 - math.fsum(r.satisfaction for r in records) / len(records),
    )


def mean_terms(items: Sequence[Terms]) -> Terms:
    return Terms(
        unmet_essential_ml=statistics.fmean(t.unmet_essential_ml for t in items),
        unmet_discretionary_ml=statistics.fmean(t.unmet_discretionary_ml for t in items),
        spend_usd=statistics.fmean(t.spend_usd for t in items),
        severe_shortage_days=statistics.fmean(t.severe_shortage_days for t in items),
        satisfaction_loss=statistics.fmean(t.satisfaction_loss for t in items),
    )


def build_normalizer(reference: Sequence[Terms], floors: NormalizerFloors) -> Terms:
    """Per-term scales: mean of the reference (Variant A dev) outcomes, floored."""
    m = mean_terms(reference)
    return Terms(
        unmet_essential_ml=max(m.unmet_essential_ml, floors.unmet_essential_ml),
        unmet_discretionary_ml=max(m.unmet_discretionary_ml, floors.unmet_discretionary_ml),
        spend_usd=max(m.spend_usd, floors.spend_usd),
        severe_shortage_days=max(m.severe_shortage_days, floors.severe_shortage_days),
        satisfaction_loss=max(m.satisfaction_loss, floors.satisfaction_loss),
    )


def objective(terms: Terms, weights: ObjectiveWeights, scale: Terms) -> float:
    return (
        weights.unmet_essential * terms.unmet_essential_ml / scale.unmet_essential_ml
        + weights.unmet_discretionary * terms.unmet_discretionary_ml / scale.unmet_discretionary_ml
        + weights.spend * terms.spend_usd / scale.spend_usd
        + weights.severe_shortage_days * terms.severe_shortage_days / scale.severe_shortage_days
        + weights.satisfaction_loss * terms.satisfaction_loss / scale.satisfaction_loss
    )


@dataclass(frozen=True, slots=True)
class PlanEvaluation:
    """Per-plan summary over the forecast samples it was evaluated on."""

    plan_id: str
    n_samples: int
    mean: float
    tail_p90: float  # 90th-percentile objective: the bad tail, since lower is better
    violations: int  # actions rejected inside rollouts (0 for pre-screened plans)


def summarize(plan_id: str, scores: Sequence[float], violations: int = 0) -> PlanEvaluation:
    if not scores:
        raise ValueError("no scores to summarize")
    return PlanEvaluation(
        plan_id=plan_id,
        n_samples=len(scores),
        mean=statistics.fmean(scores),
        tail_p90=float(np.percentile(np.asarray(scores), 90)),
        violations=violations,
    )
