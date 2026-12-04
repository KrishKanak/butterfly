from __future__ import annotations

import pytest

from scripts.tune_demand_decay import LEAD_DAYS, decay_mae, index_series


def test_index_series_pairs_lead_and_skips_missing() -> None:
    idx: list[float | None] = [None, *[1.0 + 0.01 * i for i in range(10)]]
    pairs = index_series(idx)
    assert len(pairs) == 10 - LEAD_DAYS
    assert pairs[0] == (1.0, pytest.approx(1.0 + 0.01 * LEAD_DAYS))


def test_decay_mae_hand_computed() -> None:
    pairs = [(1.2, 1.1), (0.9, 1.0)]
    k = 0.5**2
    expected = (abs(1.2**k - 1.1) + abs(0.9**k - 1.0)) / 2
    assert decay_mae(pairs, 0.5, lead=2) == pytest.approx(expected)
    assert decay_mae([(1.3, 1.3)], 1.0) == 0.0  # perfect persistence
    with pytest.raises(ValueError):
        decay_mae([], 0.9)
