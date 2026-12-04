from __future__ import annotations

import numpy as np
import pytest

from simulation.config import ScenariosConfig, WorldConfig
from simulation.rng import Stream, stream_rng
from simulation.scenarios import ar1_log_multipliers, build_exogenous


@pytest.mark.parametrize("family", ["drought", "demand_surge", "pipe_failure", "combined"])
def test_each_family_builds_within_ranges(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig, family: str
) -> None:
    fam = scenarios_cfg.families[family]
    for seed in range(30):
        exo = build_exogenous(world_cfg, fam, stream_rng(seed, Stream.WORLD))
        assert len(exo.inflow_ml) == len(exo.demand_mult) == world_cfg.episode_days
        assert min(exo.inflow_ml) > 0 and min(exo.demand_mult) > 0
        assert (exo.surge is None) == (fam.demand_surge is None)
        assert (exo.failure is None) == (fam.pipe_failure is None)
        if exo.surge and fam.demand_surge:
            cfg = fam.demand_surge
            assert cfg.start_day.low <= exo.surge.start_day <= cfg.start_day.high
            assert cfg.duration_days.low <= exo.surge.duration_days <= cfg.duration_days.high
            assert cfg.multiplier.low <= exo.surge.multiplier <= cfg.multiplier.high
        if exo.failure and fam.pipe_failure:
            cfg = fam.pipe_failure
            assert cfg.day.low <= exo.failure.day <= cfg.day.high
            assert cfg.leakage_increase.low <= exo.failure.leakage_increase
            assert exo.failure.leakage_increase <= cfg.leakage_increase.high
            assert cfg.q_max_factor.low <= exo.failure.q_max_factor <= cfg.q_max_factor.high


def test_same_seed_same_trajectory(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    fam = scenarios_cfg.families["combined"]
    a = build_exogenous(world_cfg, fam, stream_rng(5, Stream.WORLD))
    b = build_exogenous(world_cfg, fam, stream_rng(5, Stream.WORLD))
    assert a == b


def test_surge_scales_demand(world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig) -> None:
    fam = scenarios_cfg.families["demand_surge"]
    exo = build_exogenous(world_cfg, fam, stream_rng(0, Stream.WORLD))
    assert exo.surge is not None
    inside = exo.demand_mult[exo.surge.start_day : exo.surge.start_day + exo.surge.duration_days]
    outside = exo.demand_mult[: exo.surge.start_day]
    assert np.mean(inside) > np.mean(outside) * 1.15


def test_ar1_multipliers_have_unit_mean() -> None:
    m = ar1_log_multipliers(np.random.default_rng(0), 200_000, 0.8, 0.35)
    assert m.mean() == pytest.approx(1.0, abs=0.02)
    assert np.std(np.log(m)) == pytest.approx(0.35, abs=0.02)
