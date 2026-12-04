from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError

from counterfactual.evaluate import (
    Objective,
    Terms,
    implied_usd_per_ml,
    mean_terms,
    normalize_to_reference,
    physical_scales,
    summarize,
)
from simulation.config import (
    ExperimentsConfig,
    ObjectiveWeights,
    ScenariosConfig,
    WorldConfig,
    load_experiments,
)
from simulation.engine import step
from simulation.runner import make_episode
from simulation.state import StepRecord


@pytest.fixture(scope="module")
def exp() -> ExperimentsConfig:
    return load_experiments()


@pytest.fixture
def obj(world_cfg: WorldConfig, exp: ExperimentsConfig) -> Objective:
    return Objective.from_config(world_cfg, exp.objective)


@pytest.fixture
def base_record(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> StepRecord:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    _, rec = step(ep.initial_state, ep.params, 40.0, 1.0)
    return rec


def test_terms_hand_computed(base_record: StepRecord, obj: Objective) -> None:
    ok = dataclasses.replace(base_record, storage_end_ml=5000.0, satisfaction=0.8)
    short = dataclasses.replace(
        base_record,
        storage_end_ml=5000.0,
        unmet_essential_ml=2.0,
        unmet_discretionary_ml=10.0,
        satisfaction=0.6,
    )
    low = dataclasses.replace(base_record, storage_end_ml=1000.0, satisfaction=0.7)  # < 10%
    t = obj.terms([ok, short, low], spend_usd=5e5)
    assert t.unmet_essential_ml == 2.0
    assert t.unmet_discretionary_ml == 10.0 + 2 * base_record.unmet_discretionary_ml
    assert t.spend_usd == 5e5
    assert t.severe_shortage_days == 2.0  # essential shortfall day + low-storage day
    assert t.satisfaction_loss == pytest.approx(1 - (0.8 + 0.6 + 0.7) / 3)
    assert t.terminal_reserve_deficit_ml == pytest.approx(0.25 * 12000.0 - 1000.0)
    assert t.curtailed_discretionary_ml == pytest.approx(3 * base_record.curtailed_discretionary_ml)
    above = obj.terms([ok], spend_usd=0.0)
    assert above.terminal_reserve_deficit_ml == 0.0  # 5000 ML is above the 3000 ML reserve


def test_empty_trajectory_rejected(obj: Objective) -> None:
    with pytest.raises(ValueError):
        obj.terms([], 0.0)


def test_physical_scales(world_cfg: WorldConfig, exp: ExperimentsConfig) -> None:
    s = physical_scales(world_cfg, exp.objective)
    ess = sum(d.essential_ml_per_day for d in world_cfg.districts)
    disc = sum(d.discretionary_ml_per_day for d in world_cfg.districts)
    assert s.unmet_essential_ml == pytest.approx(0.10 * 90 * ess)  # 10% of 90-day essential
    assert s.unmet_discretionary_ml == pytest.approx(90 * disc)
    assert s.spend_usd == world_cfg.budget.initial_usd
    assert s.severe_shortage_days == 90.0 and s.satisfaction_loss == 1.0
    assert s.terminal_reserve_deficit_ml == pytest.approx(3000.0)


def test_objective_weights_and_scales(obj: Objective) -> None:
    w = obj.weights
    unit = dataclasses.replace(obj.scale, curtailed_discretionary_ml=0.0)
    assert obj.score(unit) == pytest.approx(1.0)  # one unit of every term scores 1
    zero = Terms(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert obj.score(zero) == 0.0
    half_reserve = dataclasses.replace(zero, terminal_reserve_deficit_ml=1500.0)
    assert obj.score(half_reserve) == pytest.approx(0.5 * w.terminal_reserve)
    ess = dataclasses.replace(zero, unmet_essential_ml=obj.scale.unmet_essential_ml / 10)
    assert obj.score(ess) == pytest.approx(0.1 * w.unmet_essential)
    d = obj.scale.unmet_discretionary_ml / 10
    unplanned = dataclasses.replace(zero, unmet_discretionary_ml=d)
    curtailed = dataclasses.replace(zero, curtailed_discretionary_ml=d)
    assert obj.score(curtailed) == pytest.approx(0.5 * obj.score(unplanned))


def test_implied_dollar_values(obj: Objective) -> None:
    ess, disc, curt = implied_usd_per_ml(obj)
    # $ per objective point = budget / spend weight; then per ML of each term
    assert ess == pytest.approx(1e7 / 0.18 * 0.405 / (0.1 * 90 * 47.6))
    assert disc == pytest.approx(1e7 / 0.18 * 0.135 / (90 * 49.6))
    assert curt == pytest.approx(0.5 * disc)


def test_final_weights(exp: ExperimentsConfig) -> None:
    w = exp.objective.weights
    v02 = (0.45, 0.15, 0.20, 0.15, 0.05)
    got = (w.unmet_essential, w.unmet_discretionary, w.spend, w.severe_shortage_days)
    assert (*got, w.satisfaction_loss) == pytest.approx(tuple(0.9 * x for x in v02))
    assert w.terminal_reserve == 0.10


def test_normalize_to_reference() -> None:
    assert normalize_to_reference(0.3, 0.6) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        normalize_to_reference(0.3, 0.0)


def test_mean_terms() -> None:
    ref = [
        Terms(0.0, 100.0, 50.0, 4e6, 0.0, 0.2, 10.0),
        Terms(2.0, 300.0, 150.0, 2e6, 1.0, 0.1, 30.0),
    ]
    m = mean_terms(ref)
    assert m == Terms(1.0, 200.0, 100.0, 3e6, 0.5, pytest.approx(0.15), 20.0)  # type: ignore[arg-type]


def test_weights_must_sum_to_one(exp: ExperimentsConfig) -> None:
    data = exp.objective.weights.model_dump()
    data["spend"] = 0.5
    with pytest.raises(ValidationError):
        ObjectiveWeights.model_validate(data)


def test_summarize_mean_and_tail() -> None:
    e = summarize("p", [float(v) for v in range(1, 11)])
    assert e.mean == 5.5 and e.n_samples == 10
    assert e.tail_p90 == pytest.approx(9.1)
    with pytest.raises(ValueError):
        summarize("p", [])
