from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError

from counterfactual.evaluate import (
    Terms,
    build_normalizer,
    mean_terms,
    objective,
    summarize,
    terms_from_records,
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
def base_record(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> StepRecord:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    _, rec = step(ep.initial_state, ep.params, 40.0, 1.0)
    return rec


def test_terms_hand_computed(base_record: StepRecord) -> None:
    ok = dataclasses.replace(base_record, storage_end_ml=5000.0, satisfaction=0.8)
    short = dataclasses.replace(
        base_record,
        storage_end_ml=5000.0,
        unmet_essential_ml=2.0,
        unmet_discretionary_ml=10.0,
        satisfaction=0.6,
    )
    low = dataclasses.replace(base_record, storage_end_ml=1000.0, satisfaction=0.7)  # < 10%
    t = terms_from_records(
        [ok, short, low], spend_usd=5e5, capacity_ml=12000.0, severe_storage_frac=0.1
    )
    assert t.unmet_essential_ml == 2.0
    assert t.unmet_discretionary_ml == 10.0 + 2 * base_record.unmet_discretionary_ml
    assert t.spend_usd == 5e5
    assert t.severe_shortage_days == 2.0  # essential shortfall day + low-storage day
    assert t.satisfaction_loss == pytest.approx(1 - (0.8 + 0.6 + 0.7) / 3)


def test_empty_trajectory_rejected() -> None:
    with pytest.raises(ValueError):
        terms_from_records([], 0.0, 1.0, 0.1)


def test_objective_weights_and_scales(exp: ExperimentsConfig) -> None:
    w = exp.objective.weights
    scale = Terms(10.0, 20.0, 1e6, 2.0, 0.5)
    t = Terms(5.0, 20.0, 5e5, 1.0, 0.25)
    expected = 0.45 * 0.5 + 0.15 * 1.0 + 0.20 * 0.5 + 0.15 * 0.5 + 0.05 * 0.5
    assert objective(t, w, scale) == pytest.approx(expected)
    assert objective(scale, w, scale) == pytest.approx(1.0)  # the reference scores 1


def test_normalizer_floors_zero_terms(exp: ExperimentsConfig) -> None:
    floors = exp.objective.normalizer_floors
    ref = [Terms(0.0, 100.0, 4e6, 0.0, 0.2), Terms(0.0, 300.0, 2e6, 0.0, 0.1)]
    scale = build_normalizer(ref, floors)
    assert scale.unmet_essential_ml == floors.unmet_essential_ml
    assert scale.severe_shortage_days == floors.severe_shortage_days
    assert scale.unmet_discretionary_ml == 200.0
    assert scale.spend_usd == 3e6
    assert mean_terms(ref).satisfaction_loss == pytest.approx(0.15)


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
