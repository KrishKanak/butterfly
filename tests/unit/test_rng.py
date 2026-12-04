from __future__ import annotations

import numpy as np

from simulation.config import ScenariosConfig, WorldConfig
from simulation.rng import Stream, forecast_rng, stream_rng
from simulation.runner import make_episode
from simulation.state import canonical_json


def test_streams_reproducible_and_distinct() -> None:
    a = stream_rng(7, Stream.WORLD).random(5)
    b = stream_rng(7, Stream.WORLD).random(5)
    c = stream_rng(7, Stream.FORECAST).random(5)
    d = stream_rng(7, Stream.OBSERVATION).random(5)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)


def test_forecast_seed_independent_of_call_order() -> None:
    first = forecast_rng(3, 14).random(4)
    forecast_rng(3, 7).random(1000)  # drawing an earlier forecast must not matter
    again = forecast_rng(3, 14).random(4)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, forecast_rng(3, 21).random(4))


def test_world_identical_across_mismatch_levels(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    eps = [
        make_episode(world_cfg, scenarios_cfg, "combined", lvl, 11)
        for lvl in scenarios_cfg.mismatch_levels
    ]
    worlds = {canonical_json(e.exogenous) for e in eps}
    noises = {canonical_json(e.noise) for e in eps}
    starts = {canonical_json(e.initial_state) for e in eps}
    assert len(worlds) == len(noises) == len(starts) == 1


def test_different_seeds_give_different_worlds(
    world_cfg: WorldConfig, scenarios_cfg: ScenariosConfig
) -> None:
    a = make_episode(world_cfg, scenarios_cfg, "drought", "none", 1)
    b = make_episode(world_cfg, scenarios_cfg, "drought", "none", 2)
    assert a.exogenous != b.exogenous
