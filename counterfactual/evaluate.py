"""Deterministic scoring of simulated outcomes (SPEC.md v0.3 §9.2).

raw score = sum_i weight_i * term_i / scale_i, lower is better, with fixed physical scales
derived from config (``physical_scales``). Reported episode scores divide the raw score by
Variant A's dev-seed mean raw score for the family (``normalize_to_reference``); planning
uses the raw score, since dividing by a positive constant never changes a ranking.

The discretionary term counts unplanned shortfall at 1.0 and demand removed by restrictions
at ``restriction_curtailment_weight`` (v0.3), so restrictions are not free.

The terminal-reserve term penalizes ending below ``reserve_frac * C``. Planning rollouts run
to the end of the episode, so the same objective scores both plans and episodes.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from simulation.config import ObjectiveConfig, ObjectiveWeights, WorldConfig
from simulation.state import StepRecord

ESSENTIAL_TOL_ML = 1e-9


@dataclass(frozen=True, slots=True)
class Terms:
    unmet_essential_ml: float
    unmet_discretionary_ml: float
    curtailed_discretionary_ml: float  # removed by restrictions; weighted in the score
    spend_usd: float
    severe_shortage_days: float
    satisfaction_loss: float
    terminal_reserve_deficit_ml: float


def mean_terms(items: Sequence[Terms]) -> Terms:
    return Terms(
        unmet_essential_ml=statistics.fmean(t.unmet_essential_ml for t in items),
        unmet_discretionary_ml=statistics.fmean(t.unmet_discretionary_ml for t in items),
        curtailed_discretionary_ml=statistics.fmean(t.curtailed_discretionary_ml for t in items),
        spend_usd=statistics.fmean(t.spend_usd for t in items),
        severe_shortage_days=statistics.fmean(t.severe_shortage_days for t in items),
        satisfaction_loss=statistics.fmean(t.satisfaction_loss for t in items),
        terminal_reserve_deficit_ml=statistics.fmean(t.terminal_reserve_deficit_ml for t in items),
    )


def physical_scales(cfg: WorldConfig, objective: ObjectiveConfig) -> Terms:
    """Fixed per-term scales: what one 'unit' of each outcome is."""
    days = cfg.episode_days
    ess = days * math.fsum(d.essential_ml_per_day for d in cfg.districts)
    disc = days * math.fsum(d.discretionary_ml_per_day for d in cfg.districts)
    return Terms(
        unmet_essential_ml=objective.essential_scale_frac * ess,
        unmet_discretionary_ml=disc,
        curtailed_discretionary_ml=disc,
        spend_usd=cfg.budget.initial_usd,
        severe_shortage_days=float(days),
        satisfaction_loss=1.0,
        terminal_reserve_deficit_ml=objective.reserve_frac * cfg.reservoir.capacity_ml,
    )


@dataclass(frozen=True, slots=True)
class Objective:
    weights: ObjectiveWeights
    scale: Terms
    capacity_ml: float
    severe_storage_frac: float
    reserve_ml: float
    curtailment_weight: float

    @classmethod
    def from_config(cls, cfg: WorldConfig, objective: ObjectiveConfig) -> Objective:
        return cls(
            weights=objective.weights,
            scale=physical_scales(cfg, objective),
            capacity_ml=cfg.reservoir.capacity_ml,
            severe_storage_frac=cfg.severe_shortage_storage_frac,
            reserve_ml=objective.reserve_frac * cfg.reservoir.capacity_ml,
            curtailment_weight=objective.restriction_curtailment_weight,
        )

    def terms(self, records: Sequence[StepRecord], spend_usd: float) -> Terms:
        """Outcome terms over ``records``; ``spend_usd`` is the money spent in that window."""
        if not records:
            raise ValueError("cannot score an empty trajectory")
        severe_level = self.severe_storage_frac * self.capacity_ml
        severe = sum(
            1
            for r in records
            if r.storage_end_ml < severe_level or r.unmet_essential_ml > ESSENTIAL_TOL_ML
        )
        return Terms(
            unmet_essential_ml=math.fsum(r.unmet_essential_ml for r in records),
            unmet_discretionary_ml=math.fsum(r.unmet_discretionary_ml for r in records),
            curtailed_discretionary_ml=math.fsum(r.curtailed_discretionary_ml for r in records),
            spend_usd=spend_usd,
            severe_shortage_days=float(severe),
            satisfaction_loss=1.0 - math.fsum(r.satisfaction for r in records) / len(records),
            terminal_reserve_deficit_ml=max(0.0, self.reserve_ml - records[-1].storage_end_ml),
        )

    def score(self, t: Terms) -> float:
        w, s = self.weights, self.scale
        return (
            w.unmet_essential * t.unmet_essential_ml / s.unmet_essential_ml
            + w.unmet_discretionary
            * (t.unmet_discretionary_ml + self.curtailment_weight * t.curtailed_discretionary_ml)
            / s.unmet_discretionary_ml
            + w.spend * t.spend_usd / s.spend_usd
            + w.severe_shortage_days * t.severe_shortage_days / s.severe_shortage_days
            + w.satisfaction_loss * t.satisfaction_loss / s.satisfaction_loss
            + w.terminal_reserve * t.terminal_reserve_deficit_ml / s.terminal_reserve_deficit_ml
        )


def implied_usd_per_ml(obj: Objective) -> tuple[float, float, float]:
    """Dollars the objective trades for one ML of essential shortfall, of discretionary
    shortfall, and of restriction-curtailed discretionary demand (ignoring severe days)."""
    w, s = obj.weights, obj.scale
    usd_per_point = s.spend_usd / w.spend
    return (
        usd_per_point * w.unmet_essential / s.unmet_essential_ml,
        usd_per_point * w.unmet_discretionary / s.unmet_discretionary_ml,
        usd_per_point * w.unmet_discretionary * obj.curtailment_weight / s.unmet_discretionary_ml,
    )


def normalize_to_reference(score: float, reference_mean_score: float) -> float:
    """Episode score relative to the reference (Variant A dev-seed mean): 1.0 = as good as A."""
    if reference_mean_score <= 0:
        raise ValueError("reference score must be positive to normalize")
    return score / reference_mean_score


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
