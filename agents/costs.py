"""Token pricing and the per-run cost cap for hosted LLM runs (SPEC.md v0.3.2 §9.5).

Prices come from ``config/agent.yaml`` (copied from the published price list, with its
source and date). Every billed call is priced from the token counts the API reports. The
cap bounds the total spend of one run ID across resumes: before each call the meter adds the
call's worst case (whole prompt at the dearest input rate, the full ``max_tokens`` of output)
and stops the run with ``CostCapReachedError`` if that could cross the cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from simulation.config import HostedModelConfig, TokenPrices

PER_MTOK = 1_000_000.0  # tokens per million


class CostCapReachedError(RuntimeError):
    """The next call could push the run's spend over its cap. Not a planner fallback: the run
    stops, completed episodes stay saved, and a resume (with a higher cap) continues it."""


def price_usd(
    prices: TokenPrices,
    input_tokens: int,
    cache_write_5m_tokens: int,
    cache_write_1h_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    """Cost of one call in $ from its reported token counts (thinking is billed as output)."""
    return (
        input_tokens * prices.input
        + cache_write_5m_tokens * prices.cache_write_5m
        + cache_write_1h_tokens * prices.cache_write_1h
        + cache_read_tokens * prices.cache_read
        + output_tokens * prices.output
    ) / PER_MTOK


def worst_case_usd(
    model: HostedModelConfig, prompt_chars: int, max_tokens: int, chars_per_token: float
) -> float:
    """An upper bound on one call's cost: every prompt token at the dearest input rate (an
    uncached write or a plain read, whichever costs more) plus ``max_tokens`` of output."""
    p = model.prices_usd_per_mtok
    prompt_tokens = math.ceil(prompt_chars / chars_per_token)
    dearest_input = max(p.input, p.cache_write_5m, p.cache_write_1h)
    return (prompt_tokens * dearest_input + max_tokens * p.output) / PER_MTOK


@dataclass
class CostMeter:
    """Spend of one run ID. ``spent_usd`` starts at what earlier sessions of the run spent."""

    cap_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    by_model: dict[str, float] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        if not math.isfinite(self.cap_usd) or self.cap_usd <= 0:
            raise ValueError(f"cost cap must be a positive finite $ amount, got {self.cap_usd}")
        if self.spent_usd < 0:
            raise ValueError("spent_usd must be >= 0")

    def check(self, worst_usd: float) -> None:
        """Raise before a call that could take the run over its cap."""
        if self.spent_usd + worst_usd > self.cap_usd:
            raise CostCapReachedError(
                f"cost cap ${self.cap_usd:.2f} reached: spent ${self.spent_usd:.4f}, next call "
                f"could cost up to ${worst_usd:.4f}. Resume with a higher --cost-cap to continue."
            )

    def record(self, model: str, cost_usd: float) -> None:
        self.spent_usd += cost_usd
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0.0) + cost_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)
