"""Replay exporter (SPEC.md §10): re-run recorded episodes and write the site's replay files.

- **Cache only.** B and D are replayed through ``CacheOnlyClient``: a cache miss raises, so no
  API can ever be called. A, A+, C and C* are deterministic local policies.
- **Exact.** Each replay must reproduce the recorded raw score exactly, and B/D their recorded
  actions; otherwise the export stops and nothing is written for that run.
- **Held-out seeds** (test, confirmation) are refused unless ``--allow-test-seeds`` is given.
- **Selection by fixed rule** (``--select fixed-rule``, owner decision 2026-12-07): per family,
  the seeds of the median D - C raw-score difference, D's largest loss to C and D's largest win
  over C, computed in code; scores are never printed. Every variant present for a chosen world
  is exported (A, A+, B, C, D).

    python -m replay.export --run-id grid-v04 --select fixed-rule --mismatch moderate \\
        --arm claude-sonnet-5-5 --allow-test-seeds --out web/public/data
    python -m replay.export --run-id pilot-4 --episodes D:drought:1 --arm claude-sonnet-5-5 \\
        --out results/replay/pilot-4

Output: ``<out>/episodes/<family>-<seed>-<variant>.json`` (``ReplayEpisode``) and
``<out>/index.json`` (what was exported, why, and with which code).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agents.llm_clients import CachedClient, LLMClient, ResponseCache
from agents.planner import LLMPlannerPolicy
from agents.schemas import DecisionRecord
from counterfactual.branches import Plan, RolloutTrace, record_rollouts
from counterfactual.evaluate import Objective
from experiments.grid import EPISODES_FILE, LLM_VARIANTS, NO_ARM, EpisodeKey, check_seeds
from experiments.policies import make_policy, with_budget
from experiments.records import code_version
from experiments.run import MOCK_ARMS, mock_client
from exploratory.replay import ReplayMismatchError, _arm_agent  # pyright: ignore[reportPrivateUsage]
from replay.schema import (
    HIDDEN_NOTICE,
    Actual,
    ActualDay,
    Agent,
    AgentDecision,
    Alert,
    Candidate,
    Decision,
    HiddenTruth,
    Message,
    Meta,
    ModelCall,
    ReplayEpisode,
    SampleFuture,
    ToolCall,
)
from scripts.hosted_common import REPO
from scripts.replay_hosted import CacheOnlyClient
from simulation.actions import Action
from simulation.config import (
    AgentConfig,
    ExperimentsConfig,
    ReplayConfig,
    ScenariosConfig,
    WorldConfig,
    decision_config_hash,
    load_agent,
    load_experiments,
    load_scenarios,
    load_world,
)
from simulation.runner import Episode, EpisodeResult, make_episode, run_episode
from simulation.state import to_jsonable

ROLES = ("median", "largest_loss", "largest_win")  # D - C, raw score (lower is better)


@dataclass(frozen=True, slots=True)
class Chosen:
    family: str
    seed: int
    roles: tuple[str, ...]  # one world can fill more than one role


# --------------------------------------------------------------------------- selection


def select_fixed_rule(
    entries: Sequence[dict[str, Any]], arm: str, mismatch: str, budget: int
) -> list[Chosen]:
    """Per family: the seeds of the median, largest and smallest D - C raw-score difference.

    Sorted by (difference, seed); the median is the lower median (index (n - 1) // 2). Only
    the chosen seeds leave this function: never the differences themselves."""
    d: dict[tuple[str, int], float] = {}
    c: dict[tuple[str, int], float] = {}
    for e in entries:
        k = EpisodeKey.of(e)
        if k.mismatch != mismatch or k.rollout_budget != budget:
            continue
        if k.variant == "D" and k.arm == arm:
            d[(k.family, k.seed)] = float(e["raw_score"])
        elif k.variant == "C" and k.arm == NO_ARM:
            c[(k.family, k.seed)] = float(e["raw_score"])
    if set(d) != set(c) or not d:
        raise ValueError("selection needs complete D/C pairs at this mismatch level and budget")
    out: list[Chosen] = []
    for family in sorted({f for f, _ in d}):
        diffs = sorted((d[(f, s)] - c[(f, s)], s) for f, s in d if f == family)
        picks = {
            "median": diffs[(len(diffs) - 1) // 2][1],
            "largest_loss": diffs[-1][1],
            "largest_win": diffs[0][1],
        }
        by_seed: dict[int, list[str]] = defaultdict(list)
        for role in ROLES:
            by_seed[picks[role]].append(role)
        out += [Chosen(family, s, tuple(r)) for s, r in sorted(by_seed.items())]
    return out


def parse_episode(spec: str) -> tuple[str, str, int]:
    """``VARIANT:family:seed``."""
    parts = spec.split(":")
    if len(parts) != 3 or not parts[2].isdigit():
        raise ValueError(f"episode spec {spec!r} must be VARIANT:family:seed")
    return parts[0], parts[1], int(parts[2])


# --------------------------------------------------------------------------- export


def _r(x: float, nd: int) -> float:
    return round(float(x), nd)


def _plan_id_of(actions: Sequence[Action]) -> str | None:
    """The plan id these decision actions came from, if they form a plan."""
    fields: dict[str, Any] = {}
    for a in actions:
        if a.kind == "set_restriction":
            fields["restriction"] = a.level
        elif a.kind == "start_repair":
            fields["repair"] = a.project_id
        elif a.kind == "order_import":
            fields["import_volume_ml"] = a.volume_ml
            fields["import_days"] = a.days
    if "restriction" not in fields:
        return None
    return Plan(**fields).plan_id


def _candidates(
    traces: Sequence[RolloutTrace], spend0_usd: float, chosen: str | None, rc: ReplayConfig
) -> list[Candidate]:
    by_plan: dict[str, dict[int, RolloutTrace]] = defaultdict(dict)
    for t in traces:  # a plan re-simulated on more samples keeps each sample once
        by_plan[t.branch.plan_id].setdefault(t.branch.sample_index, t)
    out: list[Candidate] = []
    lo_q, hi_q = rc.fan_quantiles
    for plan_id, samples in by_plan.items():
        ts = [samples[i] for i in sorted(samples)]
        scores = np.array([t.branch.score for t in ts])
        out.append(
            Candidate(
                plan_id=plan_id,
                chosen=plan_id == chosen,
                n_samples=len(ts),
                mean_score=_r(float(scores.mean()), rc.score_decimals),
                p10_score=_r(float(np.quantile(scores, lo_q)), rc.score_decimals),
                p90_score=_r(float(np.quantile(scores, hi_q)), rc.score_decimals),
                samples=[
                    SampleFuture(
                        sample_index=t.branch.sample_index,
                        score=_r(t.branch.score, rc.score_decimals),
                        days=[r.day for r in t.records],
                        storage_ml=[_r(r.storage_end_ml, rc.ml_decimals) for r in t.records],
                        unmet_essential_ml=[
                            _r(r.unmet_essential_ml, rc.ml_decimals) for r in t.records
                        ],
                        spend_usd=[
                            _r(r.spend_usd - spend0_usd, rc.usd_decimals) for r in t.records
                        ],
                        handover_day=None
                        if t.handover_offset is None
                        else t.records[0].day + t.handover_offset,
                    )
                    for t in ts
                ],
            )
        )
    return out


def _actual(ep: Episode, res: EpisodeResult, rc: ReplayConfig) -> Actual:
    ml, usd, fr = rc.ml_decimals, rc.usd_decimals, rc.frac_decimals
    days: list[ActualDay] = []
    alerts: list[Alert] = []
    for rec, obs in zip(res.records, res.observations, strict=True):
        days.append(
            ActualDay(
                day=rec.day,
                storage_ml=_r(rec.storage_end_ml, ml),
                observed_storage_ml=_r(obs.storage_ml, ml),
                inflow_ml=_r(rec.inflow_ml, ml),
                demand_essential_ml=[_r(x, ml) for x in rec.demand_essential_ml],
                demand_discretionary_ml=[_r(x, ml) for x in rec.demand_discretionary_ml],
                served_essential_ml=[_r(x, ml) for x in rec.served_essential_ml],
                served_discretionary_ml=[_r(x, ml) for x in rec.served_discretionary_ml],
                unmet_essential_ml=_r(rec.unmet_essential_ml, ml),
                unmet_discretionary_ml=_r(rec.unmet_discretionary_ml, ml),
                curtailed_discretionary_ml=_r(rec.curtailed_discretionary_ml, ml),
                import_received_ml=_r(rec.import_reservoir_ml + rec.import_district_used_ml, ml),
                restriction=rec.restriction,
                satisfaction=_r(rec.satisfaction, fr),
                budget_usd=_r(rec.budget_usd, usd),
                spend_usd=_r(rec.spend_usd, usd),
                failure_event=rec.failure_event,
                repairs_completed=list(rec.repairs_completed),
            )
        )
        if rec.failure_event:
            alerts.append(Alert(day=rec.day, kind="failure", message="Pipe failure"))
        for rid in rec.repairs_completed:
            alerts.append(Alert(day=rec.day, kind="repair_done", message=f"Repair done: {rid}"))
        if rec.unmet_essential_ml > 0:
            alerts.append(
                Alert(
                    day=rec.day,
                    kind="essential_shortfall",
                    message=f"Essential demand unmet: {_r(rec.unmet_essential_ml, ml)} ML",
                )
            )
    for dec in res.decisions:
        rejected = [o for o in dec.outcomes if o != "applied"]
        if rejected:
            alerts.append(
                Alert(day=dec.day, kind="gate_rejected", message=f"Gate rejected: {rejected[0]}")
            )
    alerts.sort(key=lambda a: a.day)
    return Actual(days=days, alerts=alerts)


def _agent(records: Sequence[DecisionRecord]) -> Agent:
    systems = {m.content for r in records for m in r.transcript or [] if m.role == "system"}
    if len(systems) > 1:
        raise ReplayMismatchError("decisions have different system prompts")
    decisions = [
        AgentDecision(
            day=r.day,
            source=r.source,
            plan_id=r.plan_id,
            rationale=r.rationale,
            evidence=r.evidence,
            retries=r.retries,
            fallback_reason=r.fallback_reason,
            rollouts_used=r.rollouts_used,
            rollout_budget=r.rollout_budget,
            tool_calls=[
                ToolCall(
                    name=t.name,
                    ok=t.ok,
                    error_code=t.error_code,
                    rollouts_charged=t.rollouts_charged,
                )
                for t in r.tool_calls
            ],
            model_calls=[
                ModelCall(
                    stage=c.stage,
                    valid=c.valid,
                    error=c.error,
                    input_tokens=c.input_tokens or c.prompt_tokens,
                    output_tokens=c.completion_tokens,
                    cache_read_tokens=c.cache_read_tokens,
                    cache_write_tokens=c.cache_write_tokens,
                    latency_s=c.latency_s,
                    cost_usd=c.cost_usd,
                    stop_reason=c.stop_reason,
                )
                for c in r.llm_calls
            ],
            transcript=[
                Message(role=m.role, content=m.content)
                for m in r.transcript or []
                if m.role != "system"
            ],
        )
        for r in records
    ]
    return Agent(
        model=records[0].model if records else "",
        prompt_version=records[0].prompt_version if records else "",
        system_prompt=next(iter(systems), None),
        decisions=decisions,
    )


def _hidden(ep: Episode, rc: ReplayConfig) -> HiddenTruth:
    surge = ep.exogenous.surge
    fail = ep.exogenous.failure
    return HiddenTruth(
        notice=HIDDEN_NOTICE,
        mismatch=to_jsonable(ep.mismatch),
        true_params=to_jsonable(ep.params),
        planning_model_params=to_jsonable(ep.planning_model.params),
        surge=None if surge is None else to_jsonable(surge),
        failure=None if fail is None else to_jsonable(fail),
        true_inflow_ml=[_r(x, rc.ml_decimals) for x in ep.exogenous.inflow_ml],
        true_demand_multiplier=[_r(x, rc.frac_decimals) for x in ep.exogenous.demand_mult],
    )


def export_episode(
    entry: dict[str, Any],
    exp: ExperimentsConfig,
    world: WorldConfig,
    scen: ScenariosConfig,
    base: AgentConfig,
    client: LLMClient,
    exporter_version: dict[str, Any],
) -> ReplayEpisode:
    """Replay one recorded episode exactly and build its replay file."""
    key = EpisodeKey.of(entry)
    rc = exp.replay
    agent_cfg = with_budget(_arm_agent(base, key.arm), key.rollout_budget)
    ep = make_episode(world, scen, key.family, key.mismatch, key.seed)
    if ep.config_hash != entry["config_hash"]:
        raise ReplayMismatchError(f"{key}: world/scenario config differs from the run")
    objective = Objective.from_config(world, exp.objective)
    llm = key.variant in LLM_VARIANTS
    pol = make_policy(key, ep, world, agent_cfg, objective, client if llm else None, None)
    with record_rollouts() as traces:
        res = run_episode(ep, pol)
    score = objective.score(objective.terms(res.records, res.final_state.spend_usd))
    if score != entry["raw_score"]:
        raise ReplayMismatchError(f"{key}: replayed score {score!r} != {entry['raw_score']!r}")
    records: list[DecisionRecord] = []
    if isinstance(pol, LLMPlannerPolicy):
        recorded = [DecisionRecord.model_validate(d) for d in entry["decision_records"]]
        if [r.actions for r in pol.records] != [r.actions for r in recorded]:
            raise ReplayMismatchError(f"{key}: replayed actions differ from the run")
        records = recorded  # the run's own records: billed cost and measured latency

    by_day: dict[int, list[RolloutTrace]] = defaultdict(list)
    for t in traces:
        by_day[t.branch.forecast_day].append(t)
    days = [d.day for d in res.decisions]
    if len(set(days)) != len(days) or not set(by_day) <= set(days):
        raise ReplayMismatchError(f"{key}: rollouts do not map one-to-one onto decision days")
    plan_by_day = {r.day: r.plan_id for r in records}
    decisions: list[Decision] = []
    for dec in res.decisions:
        chosen = plan_by_day.get(dec.day) if records else _plan_id_of(dec.actions)
        day_traces = by_day.get(dec.day, [])
        spend0 = res.observations[dec.day].spend_usd
        decisions.append(
            Decision(
                day=dec.day,
                reason=dec.reason,
                actions=[a.model_dump(mode="json") for a in dec.actions],
                outcomes=list(dec.outcomes),
                gate_accepted=all(o == "applied" for o in dec.outcomes),
                chosen_plan_id=chosen,
                rollouts_used=len(day_traces),
                candidates=_candidates(day_traces, spend0, chosen, rc),
            )
        )

    p = ep.params
    meta = Meta(
        run_id=str(entry["run_id"]),
        variant=key.variant,
        arm=key.arm,
        family=key.family,
        mismatch=key.mismatch,
        seed=key.seed,
        rollout_budget=key.rollout_budget,
        config_hash=ep.config_hash,
        decision_config_hash=decision_config_hash(agent_cfg) if llm else None,
        run_git_commit=entry.get("git_commit"),
        exporter_git_commit=exporter_version["git_commit"],
        exporter_git_dirty=bool(exporter_version["git_dirty"]),
        raw_score=score,
        terms={k: float(v) for k, v in entry["terms"].items()},
        episode_days=world.episode_days,
        planning_horizon_days=world.planning_horizon_days,
        capacity_ml=p.capacity_ml,
        initial_budget_usd=world.budget.initial_usd,
        district_ids=list(p.district_ids),
        repair_ids=list(p.repair_ids),
    )
    if llm and meta.decision_config_hash != entry.get("decision_config_hash"):
        raise ReplayMismatchError(f"{key}: decision config differs from the run")
    return ReplayEpisode(
        meta=meta,
        actual=_actual(ep, res, rc),
        decisions=decisions,
        agent=_agent(records) if records else None,
        hidden_truth=_hidden(ep, rc),
    )


def episode_filename(meta: Meta) -> str:
    v = meta.variant.replace("+", "plus").replace("*", "star")
    return f"{meta.family}-{meta.seed}-{v}.json"


# --------------------------------------------------------------------------- CLI


def _entries(run_id: str) -> list[dict[str, Any]]:
    path = REPO / "results" / "experiments" / run_id / EPISODES_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument(
        "--arm", required=True, help="model label of the B/D arm, e.g. claude-sonnet-5-5"
    )
    ap.add_argument("--mismatch", default="moderate")
    ap.add_argument("--budget", type=int, default=100, help="rollout budget of the C/D cells")
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--select", choices=["fixed-rule"])
    how.add_argument("--episodes", nargs="+", help="VARIANT:family:seed (one variant only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-test-seeds", action="store_true", help="owner approval for held-out")
    args = ap.parse_args(argv)

    exp, world, scen, base = load_experiments(), load_world(), load_scenarios(), load_agent()
    entries = _entries(args.run_id)

    def wanted(e: dict[str, Any]) -> bool:
        k = EpisodeKey.of(e)
        right_arm = k.arm == (args.arm if k.variant in LLM_VARIANTS else NO_ARM)
        return right_arm and k.mismatch == args.mismatch and k.rollout_budget == args.budget

    roles: dict[tuple[str, int], tuple[str, ...]] = {}
    if args.select:
        chosen = select_fixed_rule(entries, args.arm, args.mismatch, args.budget)
        roles = {(c.family, c.seed): c.roles for c in chosen}
        todo = [e for e in entries if wanted(e) and (e["family"], int(e["seed"])) in roles]
    else:
        specs = {parse_episode(s) for s in args.episodes}
        todo = [
            e for e in entries if wanted(e) and (e["variant"], e["family"], int(e["seed"])) in specs
        ]
        if len(todo) != len(specs):
            print(f"found {len(todo)} of {len(specs)} requested episodes", file=sys.stderr)
            return 2
    check_seeds({int(e["seed"]) for e in todo}, exp, args.allow_test_seeds)

    # The mock arm (CI, smoke runs) replays with the deterministic mock; any other arm only from
    # the response cache, never the API.
    client: LLMClient = (
        mock_client(args.arm)
        if args.arm in MOCK_ARMS
        else CachedClient(CacheOnlyClient(), ResponseCache(REPO / base.llm.cache_path))
    )
    version = code_version()
    files: list[ReplayEpisode] = [
        export_episode(e, exp, world, scen, base, client, version) for e in todo
    ]  # all replays succeed before anything is written

    out_dir = args.out / "episodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for f in files:
        name = episode_filename(f.meta)
        body = f.model_dump_json()
        (out_dir / name).write_text(body)
        index.append(
            {
                "file": f"episodes/{name}",
                "variant": f.meta.variant,
                "family": f.meta.family,
                "seed": f.meta.seed,
                "roles": list(roles.get((f.meta.family, f.meta.seed), ())),
                "bytes": len(body.encode()),
            }
        )
    index.sort(key=lambda x: (x["family"], x["seed"], x["variant"]))
    manifest = {
        "replay_version": files[0].replay_version if files else None,
        "run_id": args.run_id,
        "arm": args.arm,
        "mismatch": args.mismatch,
        "rollout_budget": args.budget,
        "selection": "fixed-rule: per family, median / largest loss / largest win of D - C "
        "raw score (lower median; ties broken by seed)"
        if args.select
        else "explicit episodes",
        "exporter": version,
        "episodes": index,
    }
    (args.out / "index.json").write_text(json.dumps(manifest, indent=1))
    sizes = [x["bytes"] for x in index]
    print(
        f"exported {len(index)} episodes to {args.out} "
        f"({sum(sizes) / 1e6:.2f} MB; median {statistics.median(sizes) / 1e3:.0f} kB)"
        if sizes
        else "nothing exported"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
