"""Observation noise (Phase 1 change request 2): leakage is not exactly recoverable from
one day of observations, and noise never changes the world trajectory."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from simulation.actions import Action
from simulation.config import ScenariosConfig, WorldConfig
from simulation.engine import step
from simulation.observe import observe
from simulation.runner import Episode, make_episode, run_episode
from simulation.state import Observation, canonical_json


class Idle:
    def decide(self, obs: Observation) -> Sequence[Action]:
        return ()


def _noiseless(cfg: WorldConfig) -> WorldConfig:
    noise = cfg.observation_noise.model_copy(update={"delivery_sigma": 0.0, "inflow_sigma": 0.0})
    return cfg.model_copy(update={"observation_noise": noise})


def leakage_estimate(obs: Observation) -> float:
    """Back-calculate yesterday's leakage from one observation (no-overflow day)."""
    assert obs.prev_storage_ml is not None and obs.prev_inflow_obs_ml is not None
    assert obs.prev_metered_delivery_ml is not None and obs.prev_import_reservoir_ml is not None
    assert obs.prev_import_district_used_ml is not None
    withdrawal = (
        obs.prev_storage_ml - obs.storage_ml + obs.prev_inflow_obs_ml + obs.prev_import_reservoir_ml
    )
    delivered = math.fsum(obs.prev_metered_delivery_ml) - obs.prev_import_district_used_ml
    return 1.0 - delivered / withdrawal


def _day1(ep: Episode) -> tuple[Observation, float]:
    """Observation at the start of day 1 after an idle day 0, and day 0's true leakage."""
    exo = ep.exogenous
    s1, rec0 = step(ep.initial_state, ep.params, exo.inflow_ml[0], exo.demand_mult[0])
    assert rec0.overflow_ml == 0.0
    return observe(s1, ep.params.capacity_ml, rec0, ep.noise), rec0.leakage_frac


def test_estimator_is_exact_without_noise(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    """Sanity check: with zero noise the estimator recovers lambda, so noise is what blocks it."""
    ep = make_episode(_noiseless(world_cfg), scenarios_cfg, "drought", "none", 0)
    obs, true_lam = _day1(ep)
    assert abs(leakage_estimate(obs) - true_lam) < 1e-9


def test_leakage_not_recoverable_from_one_day_with_noise(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    errors: list[float] = []
    for seed in range(40):
        ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", seed)
        obs, true_lam = _day1(ep)
        err = leakage_estimate(obs) - true_lam
        assert abs(err) > 1e-6
        errors.append(err)
    assert float(np.std(errors)) > 0.01  # material uncertainty, not rounding dust


def test_world_identical_with_and_without_observation_noise(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    for family in scenarios_cfg.families:
        noisy = make_episode(world_cfg, scenarios_cfg, family, "moderate", 3)
        clean = make_episode(_noiseless(world_cfg), scenarios_cfg, family, "moderate", 3)
        assert canonical_json(noisy.exogenous) == canonical_json(clean.exogenous)
        assert canonical_json(noisy.initial_state) == canonical_json(clean.initial_state)
        assert noisy.noise != clean.noise
        rn = run_episode(noisy, Idle())
        rc = run_episode(clean, Idle())
        assert canonical_json(rn.records) == canonical_json(rc.records)


def test_noise_is_mean_preserving(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "drought", "none", 0)
    factors = np.array(ep.noise.delivery_factor)
    assert factors.shape == (90, 4)
    assert abs(float(factors.mean()) - 1.0) < 0.02


def test_observation_exposes_no_hidden_fields() -> None:
    hidden = {"failure_leakage_add", "failure_q_max_factor", "leakage_reduction", "finish_day"}
    fields = {f.name for f in dataclasses.fields(Observation)}
    assert not fields & hidden
    assert "leakage_frac" not in fields and "inflow_ml" not in fields
