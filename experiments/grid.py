"""Episode keys, seed sets and the guard that keeps held-out test seeds out of unapproved runs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from simulation.config import ExperimentsConfig

Variant = Literal["A", "A+", "B", "C", "C*", "D"]
VARIANTS: tuple[Variant, ...] = ("A", "A+", "B", "C", "C*", "D")
LLM_VARIANTS: frozenset[str] = frozenset({"B", "D"})
NO_ARM = "-"  # the arm of a variant without an LLM
EPISODES_FILE = "episodes.jsonl"  # a run's live results; the only file the analysis reads


class HeldOutSeedsNotAllowedError(ValueError):
    """A run asked for held-out test seeds without ``allow_test_seeds``."""


@dataclass(frozen=True, order=True)
class EpisodeKey:
    """One episode of a run. Every variant on the same (family, mismatch, seed) sees the same
    world and the same forecast samples: the pairing of the analysis."""

    arm: str  # model label (``model`` or ``model:off``/``model:adaptive``); NO_ARM without LLM
    variant: Variant
    family: str
    mismatch: str
    seed: int
    rollout_budget: int  # rollouts per decision for C and D; recorded, unused by A, A+, B, C*

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def of(record: dict[str, Any]) -> EpisodeKey:
        return EpisodeKey(
            record["arm"],
            record["variant"],
            record["family"],
            record["mismatch"],
            int(record["seed"]),
            int(record["rollout_budget"]),
        )

    def label(self) -> str:
        arm = "" if self.arm == NO_ARM else f"{self.arm} "
        return (
            f"{arm}{self.variant} {self.family} {self.mismatch} seed {self.seed} "
            f"budget {self.rollout_budget}"
        )


def held_out_seeds(exp: ExperimentsConfig) -> tuple[int, ...]:
    first = exp.seeds.test_first
    return tuple(range(first, first + exp.seeds.test_per_family))


def parse_seeds(spec: str, exp: ExperimentsConfig) -> tuple[int, ...]:
    """``dev``, ``test``, ``dev:1-2``, ``test:0-9`` (indices into the set) or ``3,5,7``."""
    kind, _, rng = spec.partition(":")
    if kind in ("dev", "test"):
        pool = exp.seeds.dev if kind == "dev" else held_out_seeds(exp)
        if not rng:
            return tuple(pool)
        lo, _, hi = rng.partition("-")
        return tuple(pool[int(lo) : int(hi or lo) + 1])
    return tuple(int(s) for s in spec.split(","))


def check_seeds(seeds: Iterable[int], exp: ExperimentsConfig, allow_test_seeds: bool) -> None:
    """Refuse seeds that are neither development nor test seeds, and test seeds unless the
    run was explicitly allowed to use them (owner approval, SPEC §9.5)."""
    dev, test = set(exp.seeds.dev), set(held_out_seeds(exp))
    seeds = set(seeds)
    unknown = seeds - dev - test
    if unknown:
        raise ValueError(f"seeds {sorted(unknown)} are neither development nor test seeds")
    if seeds & test and not allow_test_seeds:
        raise HeldOutSeedsNotAllowedError(
            f"seeds {sorted(seeds & test)} are held-out test seeds: pass --allow-test-seeds "
            "only for an owner-approved run"
        )


def expand(
    variants: Sequence[Variant],
    arms: Sequence[str],
    families: Sequence[str],
    mismatch_levels: Sequence[str],
    seeds: Sequence[int],
    budgets: Sequence[int],
) -> list[EpisodeKey]:
    """Every episode of the grid. LLM variants run once per arm; the others once (NO_ARM).
    B has no rollouts and C* is unbudgeted, so they run at the first budget only."""
    keys: set[EpisodeKey] = set()
    for v in variants:
        for arm in arms if v in LLM_VARIANTS else (NO_ARM,):
            for b in budgets if v in ("C", "D") else budgets[:1]:
                for f in families:
                    for m in mismatch_levels:
                        for s in seeds:
                            keys.add(EpisodeKey(arm, v, f, m, s, b))
    return sorted(keys)
