"""EXPLORATORY (not pre-registered): $0 local replay of recorded harness episodes, to see
what each policy did (actions, spend by kind and phase, daily restriction and storage).

- A, A+, C and C* are deterministic local policies, re-run with the harness's ``make_policy``.
- B and D are replayed from the response cache through ``CacheOnlyClient``: a cache miss
  raises, so the API can never be called.
- Every replay must reproduce the recorded raw score exactly (and B/D their recorded
  actions); otherwise the replay stops.
- Held-out test seeds are refused unless ``--allow-test-seeds`` is given (owner approval).

The rows include hidden world data (mismatch draw, true surge window) for offline analysis
only; they are never shown to a planner.

    python -m exploratory.replay --run-id grid-v04 --families drought demand_surge \\
        --variants A+ C D --allow-test-seeds --out results/exploratory/grid-v04-replay.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agents.llm_clients import CachedClient, LLMClient, ResponseCache
from agents.planner import LLMPlannerPolicy
from counterfactual.evaluate import Objective
from experiments.grid import (
    EPISODES_FILE,
    LLM_VARIANTS,
    NO_ARM,
    EpisodeKey,
    HeldOutSeedsNotAllowedError,
    check_seeds,
)
from experiments.policies import make_policy, with_budget
from experiments.run import MOCK_ARMS
from scripts.hosted_common import REPO, hosted_agent
from scripts.replay_hosted import CacheOnlyClient
from scripts.run_hosted import parse_arm
from simulation.actions import import_cost_usd
from simulation.config import (
    AgentConfig,
    ExperimentsConfig,
    ScenariosConfig,
    WorldConfig,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.runner import Episode, EpisodeResult, make_episode, run_episode

PHASE_DAYS = 30  # days per spend phase in the summary (0-29, 30-59, ...)


class ReplayMismatchError(RuntimeError):
    """A replay did not reproduce its recorded episode."""


def select(
    entries: Sequence[dict[str, Any]], families: Sequence[str], variants: Sequence[str]
) -> list[dict[str, Any]]:
    return [e for e in entries if e["family"] in families and e["variant"] in variants]


def replay_rows(
    entries: Sequence[dict[str, Any]],
    exp: ExperimentsConfig,
    allow_test_seeds: bool,
    world: WorldConfig | None = None,
    scen: ScenariosConfig | None = None,
    base: AgentConfig | None = None,
    client: LLMClient | None = None,
) -> list[dict[str, Any]]:
    """Replay ``entries`` (result lines) and return one summary row each. Checks the seeds
    first, so nothing is replayed if any entry is a test seed without permission."""
    check_seeds({int(e["seed"]) for e in entries}, exp, allow_test_seeds)
    world = world or load_world()
    scen = scen or load_scenarios()
    base = base or load_agent()
    objective = Objective.from_config(world, exp.objective)
    if client is None:
        client = CachedClient(CacheOnlyClient(), ResponseCache(REPO / base.llm.cache_path))
    rows: list[dict[str, Any]] = []
    for e in entries:
        key = EpisodeKey.of(e)
        agent = with_budget(_arm_agent(base, key.arm), key.rollout_budget)
        ep = make_episode(world, scen, key.family, key.mismatch, key.seed)
        if ep.config_hash != e["config_hash"]:
            raise ReplayMismatchError(f"{key}: world/scenario config differs from the run")
        llm = key.variant in LLM_VARIANTS
        pol = make_policy(key, ep, world, agent, objective, client if llm else None, None)
        res = run_episode(ep, pol)
        score = objective.score(objective.terms(res.records, res.final_state.spend_usd))
        if score != e["raw_score"]:
            raise ReplayMismatchError(f"{key}: replayed score {score!r} != {e['raw_score']!r}")
        if isinstance(pol, LLMPlannerPolicy):
            recorded = [d["actions"] for d in e["decision_records"]]
            if [r.actions for r in pol.records] != recorded:
                raise ReplayMismatchError(f"{key}: replayed actions differ from the run")
        rows.append(summarize(key, ep, res, score, e["terms"]))
    return rows


def _arm_agent(base: AgentConfig, arm: str) -> AgentConfig:
    if arm == NO_ARM or arm in MOCK_ARMS:
        return base
    _, model, thinking = parse_arm(arm)
    return hosted_agent(base, model, thinking)


def summarize(
    key: EpisodeKey, ep: Episode, res: EpisodeResult, score: float, terms: dict[str, float]
) -> dict[str, Any]:
    """Spend by kind and phase, imports, repairs, daily restriction and storage."""
    p = ep.params
    spend: defaultdict[str, float] = defaultdict(float)
    spend_by_phase: defaultdict[int, float] = defaultdict(float)
    imports: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    for dec in res.decisions:
        for act, outcome in zip(dec.actions, dec.outcomes, strict=True):
            if outcome != "applied":
                continue
            if act.kind == "order_import":
                cost = import_cost_usd(act.volume_ml, p)
                imports.append({"day": dec.day, "volume_ml": act.volume_ml, "days": act.days})
                kind = "import"
            elif act.kind == "start_repair":
                cost = p.repair_cost_usd[p.repair_ids.index(act.project_id)]
                repairs.append({"day": dec.day, "id": act.project_id})
                kind = f"repair:{act.project_id}"
            else:
                continue
            spend[kind] += cost
            spend_by_phase[dec.day // PHASE_DAYS] += cost
    total = sum(spend.values())
    if abs(total - res.final_state.spend_usd) > 1e-6:
        raise ReplayMismatchError(f"{key}: spend by action {total} != {res.final_state.spend_usd}")
    recs = res.records
    surge = ep.exogenous.surge
    return {
        "variant": key.variant,
        "family": key.family,
        "mismatch_level": key.mismatch,
        "seed": key.seed,
        "raw_score": score,
        "terms": terms,
        "spend_total": total,
        "spend_by_kind": dict(spend),
        "spend_by_phase": {str(k): v for k, v in sorted(spend_by_phase.items())},
        "imports": imports,
        "repairs": repairs,
        "first_restriction_day": next((r.day for r in recs if r.restriction > 0), None),
        "daily_restriction": [r.restriction for r in recs],
        "daily_storage_ml": [r.storage_end_ml for r in recs],
        "storage_end_ml": recs[-1].storage_end_ml,
        "import_received_ml": sum(r.import_reservoir_ml + r.import_district_used_ml for r in recs),
        "mismatch": {
            "leakage_error": ep.mismatch.leakage_error,
            "elasticity_error": ep.mismatch.elasticity_error,
            "forecast_bias": ep.mismatch.forecast_bias,
            "repair_delay_days": list(ep.mismatch.repair_delay_days),
        },
        "repair_ids": list(p.repair_ids),
        "surge": None
        if surge is None
        else {
            "start_day": surge.start_day,
            "duration_days": surge.duration_days,
            "multiplier": surge.multiplier,
        },
        "decisions": len(res.decisions),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSON file for the rows")
    ap.add_argument(
        "--allow-test-seeds",
        action="store_true",
        help="replay held-out test seeds (owner-approved exploratory analysis only)",
    )
    args = ap.parse_args(argv)
    path = REPO / "results" / "experiments" / args.run_id / EPISODES_FILE
    lines = path.read_text().splitlines()
    entries = select([json.loads(x) for x in lines if x.strip()], args.families, args.variants)
    if not entries:
        print("error: no recorded episode matches", file=sys.stderr)
        return 2
    try:
        rows = replay_rows(entries, load_experiments(), args.allow_test_seeds)
    except (HeldOutSeedsNotAllowedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows) + "\n")
    print(f"EXPLORATORY: {len(rows)} episodes replayed exactly ($0); rows in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
