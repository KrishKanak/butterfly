"""Replay exporter (Phase 5): exact, cache-only replays; a valid versioned schema; hypothetical
futures kept apart from actual history; hidden truth in its own section; fixed-rule selection."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from agents.llm_clients import CachedClient, HeuristicMock, LLMClient, ResponseCache
from counterfactual.evaluate import Objective
from experiments.grid import NO_ARM, EpisodeKey, HeldOutSeedsNotAllowedError
from experiments.runner import RunContext, run_one
from exploratory.replay import ReplayMismatchError
from replay import export
from replay.export import export_episode, select_fixed_rule
from replay.schema import HIDDEN_NOTICE, ReplayEpisode
from scripts.replay_hosted import CacheMissError, CacheOnlyClient
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig

VERSION = {"git_commit": "test", "git_dirty": False}


def _record(
    key: EpisodeKey,
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
) -> dict[str, Any]:
    ctx = RunContext(
        "t",
        world,
        scen,
        Objective.from_config(world, exp.objective),
        {NO_ARM: agent, "mock": agent},
        {NO_ARM: {}, "mock": {}},
        lambda _arm: HeuristicMock(),
        600.0,
    )
    return run_one(key, ctx)


@pytest.fixture(scope="module")
def recorded(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for v in ("A+", "C", "D"):
        arm = "mock" if v == "D" else NO_ARM
        key = EpisodeKey(arm, v, "pipe_failure", "moderate", 2, 100)  # type: ignore[arg-type]
        out[v] = _record(key, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    return out


def _export(
    entry: dict[str, Any],
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
    client: LLMClient | None = None,
) -> ReplayEpisode:
    return export_episode(entry, exp, world, scen, agent, client or HeuristicMock(), VERSION)


def test_every_variant_exports_exactly_and_round_trips(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    for v, entry in recorded.items():
        f = _export(entry, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        assert f.replay_version == 1 and f.meta.variant == v
        assert f.meta.raw_score == entry["raw_score"]
        assert len(f.actual.days) == world_cfg.episode_days
        assert ReplayEpisode.model_validate_json(f.model_dump_json()) == f


def test_hypothetical_futures_only_for_search_and_simulating_variants(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    files = {
        v: _export(e, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        for v, e in recorded.items()
    }
    assert all(not d.candidates for d in files["A+"].decisions)
    for v in ("C", "D"):
        f = files[v]
        assert any(d.candidates for d in f.decisions)
        for d in f.decisions:
            assert d.rollouts_used == sum(c.n_samples for c in d.candidates)
            assert sum(c.chosen for c in d.candidates) <= 1
            if d.candidates and d.chosen_plan_id is not None:
                assert d.chosen_plan_id in {c.plan_id for c in d.candidates}
            for c in d.candidates:
                for s in c.samples:  # each future starts on the decision day
                    assert s.days[0] == d.day
                    assert len(s.storage_ml) == len(s.days) == len(s.spend_usd)
    # D's rollouts per decision match what the planner recorded
    d_rec = recorded["D"]["decision_records"]
    assert [d.rollouts_used for d in files["D"].decisions] == [r["rollouts_used"] for r in d_rec]


def test_agent_console_only_for_llm_variants_and_system_prompt_stored_once(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    d = _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    c = _export(recorded["C"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    assert c.agent is None and d.agent is not None
    assert len(d.agent.decisions) == len(recorded["D"]["decision_records"])
    assert all(m.role != "system" for a in d.agent.decisions for m in a.transcript)


def test_hidden_truth_is_its_own_section(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    f = _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    h = f.hidden_truth
    assert h.notice == HIDDEN_NOTICE
    assert h.failure is not None  # pipe_failure: the true failure day lives here only
    assert len(h.true_inflow_ml) == world_cfg.episode_days
    # no other section carries the hidden-truth fields
    rest = f.model_dump(exclude={"hidden_truth"})
    flat = repr(rest)
    for field in ("leakage_error", "elasticity_error", "forecast_bias", "repair_delay_days"):
        assert field not in flat


def test_a_replay_that_differs_from_the_run_stops_the_export(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    bad_score = copy.deepcopy(recorded["C"])
    bad_score["raw_score"] += 1e-12
    with pytest.raises(ReplayMismatchError, match="score"):
        _export(bad_score, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    bad_actions = copy.deepcopy(recorded["D"])
    bad_actions["decision_records"][0]["actions"] = []
    with pytest.raises(ReplayMismatchError, match="actions"):
        _export(bad_actions, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)


def test_llm_replays_never_reach_an_api(
    recorded: dict[str, dict[str, Any]],
    tmp_path: Path,
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    empty = CachedClient(CacheOnlyClient(), ResponseCache(tmp_path / "empty.jsonl"))
    with pytest.raises(CacheMissError):
        _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg, empty)


def _pair(family: str, seed: int, d: float, c: float) -> list[dict[str, Any]]:
    base = {"family": family, "seed": seed, "mismatch": "moderate", "rollout_budget": 100}
    return [
        {**base, "variant": "D", "arm": "m", "raw_score": d},
        {**base, "variant": "C", "arm": NO_ARM, "raw_score": c},
    ]


def test_fixed_rule_selects_median_largest_loss_and_largest_win() -> None:
    entries: list[dict[str, Any]] = []
    diffs = {10: 0.5, 11: -0.4, 12: 0.1, 13: 0.0, 14: -0.1}  # D - C; lower median = 0.0
    for seed, diff in diffs.items():
        entries += _pair("drought", seed, 1.0 + diff, 1.0)
    entries += _pair("drought", 15, 9.0, 9.0)  # other mismatch level: ignored
    entries[-1]["mismatch"] = entries[-2]["mismatch"] = "none"
    chosen = select_fixed_rule(entries, "m", "moderate", 100)
    assert {(c.seed, c.roles) for c in chosen} == {
        (13, ("median",)),
        (10, ("largest_loss",)),
        (11, ("largest_win",)),
    }
    with pytest.raises(ValueError, match="complete"):
        select_fixed_rule(entries[:-3], "m", "moderate", 100)  # drops a C


def test_one_world_can_fill_several_roles() -> None:
    entries = _pair("combined", 1, 2.0, 1.0) + _pair("combined", 2, 1.0, 1.5)
    chosen = select_fixed_rule(entries, "m", "moderate", 100)
    assert {(c.seed, c.roles) for c in chosen} == {
        (1, ("largest_loss",)),
        (2, ("median", "largest_win")),
    }


def test_held_out_seeds_need_permission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recorded: dict[str, dict[str, Any]]
) -> None:
    held_out = copy.deepcopy(recorded["C"])
    held_out["seed"] = 1000

    def entries(_run_id: str) -> list[dict[str, Any]]:
        return [held_out]

    monkeypatch.setattr(export, "_entries", entries)
    argv = ["--run-id", "x", "--arm", "mock", "--episodes", "C:pipe_failure:1000"]
    with pytest.raises(HeldOutSeedsNotAllowedError):
        export.main([*argv, "--out", str(tmp_path)])
    assert not any(tmp_path.iterdir())  # nothing written
