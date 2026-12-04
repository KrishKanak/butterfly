"""Snapshots: immutable, content-addressed parents for counterfactual branches.

A snapshot wraps the planner's ``Observation`` (never the world state), so nothing a
branch does can reach the authoritative world.
"""

from __future__ import annotations

from dataclasses import dataclass

from simulation.state import Observation, state_hash


@dataclass(frozen=True, slots=True)
class Snapshot:
    snapshot_id: str
    obs: Observation


def take_snapshot(obs: Observation) -> Snapshot:
    return Snapshot(snapshot_id=state_hash(obs)[:16], obs=obs)
