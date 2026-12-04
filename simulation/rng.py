"""Independent seed streams (SPEC.md §7, CLAUDE.md).

Each stream is a child of ``SeedSequence(root_seed)`` with a fixed spawn key, so drawing
from one stream can never shift another. Forecast generators are additionally keyed by
the decision day, so a forecast does not depend on how many forecasts were drawn before.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class Stream(IntEnum):
    WORLD = 0
    MISMATCH = 1
    FORECAST = 2
    OBSERVATION = 3


def stream_rng(root_seed: int, stream: Stream) -> np.random.Generator:
    """Generator for one stream of an episode."""
    return np.random.default_rng(np.random.SeedSequence(root_seed, spawn_key=(int(stream),)))


def forecast_rng(root_seed: int, day: int) -> np.random.Generator:
    """Generator for the forecast drawn on ``day``; independent of earlier forecasts."""
    return np.random.default_rng(
        np.random.SeedSequence(root_seed, spawn_key=(int(Stream.FORECAST), day))
    )
