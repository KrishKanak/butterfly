"""Phase 2 acceptance properties: parent isolation and common random numbers (SPEC.md §7)."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from counterfactual.branches import BranchManager, Plan, RolloutBudget
from counterfactual.evaluate import Terms
from counterfactual.snapshots import take_snapshot
from simulation.config import ImportOption, load_agent, load_experiments
from simulation.forecast import Forecaster
from simulation.observe import observe
from simulation.runner import make_episode
from simulation.state import canonical_json
from tests.strategies import SCENARIOS, WORLD

WEIGHTS = load_experiments().objective.weights
IMPORTS = load_agent().plan_library.imports
SCALE = Terms(43.0, 45.0, 4.2e6, 1.0, 0.2)


def _plan(level: int, repair: str | None, imp: ImportOption | None) -> Plan:
    return Plan(
        restriction=level,
        repair=repair,
        import_volume_ml=imp.volume_ml if imp else None,
        import_days=imp.days if imp else None,
    )


plan_st = st.builds(
    _plan,
    st.integers(0, 3),
    st.sampled_from([None, "pressure_mgmt", "south_ring", "north_trunk"]),
    st.sampled_from([None, *IMPORTS]),
)


@settings(max_examples=40)
@given(
    family=st.sampled_from(sorted(SCENARIOS.families)),
    level=st.sampled_from(sorted(SCENARIOS.mismatch_levels)),
    seed=st.integers(0, 10_000),
    plans=st.lists(plan_st, min_size=2, max_size=4, unique_by=lambda p: p.plan_id),
)
def test_branches_isolated_and_share_samples(
    family: str, level: str, seed: int, plans: list[Plan]
) -> None:
    ep = make_episode(WORLD, SCENARIOS, family, level, seed)
    obs = observe(ep.initial_state, ep.params.capacity_ml, None, ep.noise)
    world_before = canonical_json(ep.initial_state)
    fc = Forecaster(ep.planning_model, seed).forecast(obs, 15, 4)
    mgr = BranchManager(
        take_snapshot(obs), ep.planning_model, fc, WEIGHTS, SCALE, 0.1, RolloutBudget(None), "h"
    )
    snap_before = canonical_json(mgr.snapshot)
    hashes = [[b.forecast_sample_hash for b in mgr.simulate(p, range(4))] for p in plans]
    # parent isolation: neither the snapshot nor the authoritative world changed
    assert canonical_json(mgr.snapshot) == snap_before
    assert canonical_json(ep.initial_state) == world_before
    # common random numbers: sample i is the identical path for every plan
    assert all(h == hashes[0] for h in hashes)
    # re-simulating a plan reproduces its scores exactly (no hidden state carried over)
    first = [b.score for b in mgr.branches[:4]]
    assert [b.score for b in mgr.simulate(plans[0], range(4))] == first
