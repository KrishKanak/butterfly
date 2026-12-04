"""Opt-in speed check: ``pytest -m bench``. Timing is machine-dependent, so it is excluded
from the default run and CI."""

from __future__ import annotations

import pytest

from benchmarks.bench_engine import TARGET_DAYS_PER_S, bench_decision, bench_world_episodes


@pytest.mark.bench
def test_simulation_speed_meets_target() -> None:
    for result in (bench_world_episodes(n_episodes=50, repeats=3), bench_decision(repeats=3)):
        assert result.days_per_s >= TARGET_DAYS_PER_S, result
