"""Token pricing and the per-run cost cap for hosted LLM runs (SPEC.md v0.3.2 §9.5).

Prices come from ``config/agent.yaml`` (copied from the published price list, with its
source and date). Every billed call is priced from the token counts the API reports. The
cap bounds the total spend of one run ID across resumes: before each call the meter adds the
call's worst case (whole prompt at the dearest input rate, the full ``max_tokens`` of output)
and stops the run with ``CostCapReachedError`` if that could cross the cap.
"""

from __future__ import annotations

import math
import threading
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
    """Spend of one run ID. ``spent_usd`` starts at what earlier sessions of the run spent.

    Thread-safe: parallel episodes share one meter. Before each attempt the caller reserves
    the attempt's worst case (``reserve``); the cap counts spend plus open reservations, so
    concurrent calls can never cross it together. ``settle`` replaces the reservation with
    the billed cost (or, when billing is unknown, keeps the worst case as unconfirmed spend).
    """

    cap_usd: float
    spent_usd: float = 0.0  # billed (reported usage) plus unconfirmed worst cases
    calls: int = 0
    by_model: dict[str, float] = field(default_factory=lambda: {})
    unconfirmed_usd: float = 0.0  # part of spent_usd: worst cases of attempts with unknown bill
    reserved_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.cap_usd) or self.cap_usd <= 0:
            raise ValueError(f"cost cap must be a positive finite $ amount, got {self.cap_usd}")
        if self.spent_usd < 0:
            raise ValueError("spent_usd must be >= 0")

    def check(self, worst_usd: float) -> None:
        """Raise before a call that could take the run over its cap."""
        with self._lock:
            self._check(worst_usd)

    def _check(self, worst_usd: float) -> None:
        if self.spent_usd + self.reserved_usd + worst_usd > self.cap_usd:
            raise CostCapReachedError(
                f"cost cap ${self.cap_usd:.2f} reached: spent ${self.spent_usd:.4f} "
                f"(+${self.reserved_usd:.4f} in flight), next call could cost up to "
                f"${worst_usd:.4f}. Resume with a higher --cost-cap to continue."
            )

    def reserve(self, worst_usd: float) -> float:
        """Hold ``worst_usd`` against the cap for one attempt; raise if it could cross it."""
        with self._lock:
            self._check(worst_usd)
            self.reserved_usd += worst_usd
        return worst_usd

    def settle(
        self, reserved_usd: float, model: str, billed_usd: float | None, call: bool
    ) -> float:
        """End a reservation. ``billed_usd`` None = billing unknown: the reserved worst case is
        kept as unconfirmed spend. ``call`` counts a completed call. Returns the $ counted."""
        counted = reserved_usd if billed_usd is None else billed_usd
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reserved_usd)
            self.spent_usd += counted
            if billed_usd is None:
                self.unconfirmed_usd += counted
            self.calls += int(call)
            self.by_model[model] = self.by_model.get(model, 0.0) + counted
        return counted

    def record(self, model: str, cost_usd: float) -> None:
        with self._lock:
            self.spent_usd += cost_usd
            self.calls += 1
            self.by_model[model] = self.by_model.get(model, 0.0) + cost_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd - self.reserved_usd)
