"""The decision gate: the only path by which actions reach the authoritative world.

SPEC.md v0.3 §4 and §8.2. Every variant's decision passes through ``check``:

1. schema validation: each action must parse as a typed ``Action`` (raw dicts are
   accepted and validated, so LLM-produced JSON goes through the same door);
2. hard constraints in code: ``apply_action`` checks budget, repair availability,
   concurrency, import window and delivery caps; the gate also refuses any result with a
   negative budget;
3. atomicity: the whole decision is applied, or none of it.

The gate lives in ``simulation/`` (not ``agents/`` as SPEC.md §12 sketches) because the
world loop in ``simulation.runner`` must call it and ``simulation`` may not import
``agents``. Rejection reasons mention only quantities the planner can observe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from simulation.actions import ACTION_ADAPTER, Action, Rejected, apply_action
from simulation.state import SimState, WorldParams


@dataclass(frozen=True, slots=True)
class GateVerdict:
    accepted: bool
    state: SimState  # the new state if accepted, else the unchanged input state
    actions: tuple[Action, ...]  # the validated actions (empty if schema validation failed)
    reason: str | None  # why the decision was rejected


def validate_actions(raw: Sequence[Action | Mapping[str, Any]]) -> tuple[Action, ...]:
    """Parse every action against the typed schema; raises ``ValueError`` on any failure."""
    out: list[Action] = []
    for i, item in enumerate(raw):
        try:
            out.append(ACTION_ADAPTER.validate_python(item))
        except ValidationError as exc:
            raise ValueError(
                f"action {i} fails schema validation: {exc.errors()[0]['msg']}"
            ) from exc
    return tuple(out)


def check(
    state: SimState, raw: Sequence[Action | Mapping[str, Any]], params: WorldParams
) -> GateVerdict:
    """Validate and dry-run a whole decision. Never mutates ``state``."""
    try:
        actions = validate_actions(raw)
    except ValueError as exc:
        return GateVerdict(False, state, (), str(exc))
    new = state
    for i, action in enumerate(actions):
        result = apply_action(new, action, params)
        if isinstance(result, Rejected):
            return GateVerdict(
                False, state, actions, f"action {i} ({action.kind}): {result.reason}"
            )
        new = result.state
    if new.budget_usd < 0:  # defensive: apply_action already prevents this
        return GateVerdict(False, state, actions, "decision would make the budget negative")
    return GateVerdict(True, new, actions, None)
