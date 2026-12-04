from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from simulation.config import MismatchLevel, ScenariosConfig, WorldConfig
from simulation.mismatch import belief_state, draw_mismatch, planning_params, true_params
from simulation.observe import observe
from simulation.runner import make_episode
from simulation.state import WorldParams, canonical_json


def test_none_level_has_zero_errors(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "combined", "none", 3)
    m = ep.mismatch
    assert (m.leakage_error, m.elasticity_error, m.forecast_bias) == (0.0, 0.0, 0.0)
    assert set(m.repair_delay_days) == {0}
    fam = scenarios_cfg.families["combined"]
    assert ep.planning_model.params == WorldParams.from_config(world_cfg, fam)


@pytest.mark.parametrize("level", ["moderate", "severe"])
def test_magnitudes_within_half_to_full_bound(scenarios_cfg: ScenariosConfig, level: str) -> None:
    cfg: MismatchLevel = scenarios_cfg.mismatch_levels[level]
    signs: set[float] = set()
    for seed in range(200):
        d = draw_mismatch(level, cfg, 4, np.random.default_rng(seed))
        for err, x in (
            (d.leakage_error, cfg.leakage_error_frac),
            (d.elasticity_error, cfg.elasticity_error_frac),
            (d.forecast_bias, cfg.forecast_bias_frac),
        ):
            assert 0.5 * x <= abs(err) <= x
            signs.add(float(np.sign(err)))
        assert all(0 <= v <= cfg.repair_delay_max_days for v in d.repair_delay_days)
    assert signs == {-1.0, 1.0}


def test_draw_deterministic_and_serializable(scenarios_cfg: ScenariosConfig) -> None:
    cfg = scenarios_cfg.mismatch_levels["severe"]
    a = draw_mismatch("severe", cfg, 4, np.random.default_rng(1))
    b = draw_mismatch("severe", cfg, 4, np.random.default_rng(1))
    assert canonical_json(a) == canonical_json(b)


def test_true_and_planning_params_differ_as_specified(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    fam = scenarios_cfg.families["combined"]
    nominal = WorldParams.from_config(world_cfg, fam)
    d = draw_mismatch(
        "severe", scenarios_cfg.mismatch_levels["severe"], 4, np.random.default_rng(2)
    )
    t = true_params(nominal, d)
    p = planning_params(nominal, d)
    assert t.leakage_frac == nominal.leakage_frac  # world keeps the true value
    assert t.repair_duration_days == tuple(
        a + b for a, b in zip(nominal.repair_duration_days, d.repair_delay_days, strict=True)
    )
    assert p.repair_duration_days == nominal.repair_duration_days  # planner believes nominal
    expected_lam = nominal.leakage_frac * (1 + d.leakage_error)
    expected_lam = min(max(expected_lam, nominal.leakage_min_frac), nominal.leakage_max_frac)
    assert p.leakage_frac == pytest.approx(expected_lam)
    expected_eps = min(max(nominal.restriction_elasticity * (1 + d.elasticity_error), 0.0), 1.0)
    assert p.restriction_elasticity == pytest.approx(expected_eps)


def test_belief_state_uses_believed_not_true_values(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "severe", 5)
    obs = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    b = belief_state(obs, ep.planning_model)
    assert b.storage_ml == ep.initial_state.storage_ml
    assert b.failure_leakage_add == 0.0  # no failure observed yet
    failed = dataclasses.replace(obs, failure_active=True)
    bf = belief_state(failed, ep.planning_model)
    # midpoints of the public hazard ranges, the same for every family
    assert bf.failure_leakage_add == pytest.approx(0.13)  # [0.08, 0.18]
    assert bf.failure_q_max_factor == pytest.approx(0.475)  # [0.40, 0.55]
