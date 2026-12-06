"""Exploratory replay (not pre-registered analyses): test seeds are opt-in, replays must be
exact, B/D replays never reach an API, and the summaries are consistent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.llm_clients import CachedClient, HeuristicMock, LLMClient, ResponseCache
from counterfactual.evaluate import Objective, Terms
from experiments.grid import NO_ARM, EpisodeKey, HeldOutSeedsNotAllowedError
from experiments.runner import RunContext, run_one
from exploratory.findings import contributions, pair_distribution, spearman
from exploratory.replay import ReplayMismatchError, replay_rows
from scripts.replay_hosted import CacheMissError, CacheOnlyClient
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig


def _record(
    key: EpisodeKey,
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    ctx = RunContext(
        "t",
        world,
        scen,
        Objective.from_config(world, exp.objective),
        {NO_ARM: agent, "mock": agent},
        {NO_ARM: {}, "mock": {}},
        lambda _arm: client if client is not None else HeuristicMock(),
        600.0,
    )
    return run_one(key, ctx)


def test_local_policies_replay_exactly_and_spend_adds_up(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    entries = [
        _record(
            EpisodeKey(NO_ARM, v, "drought", "moderate", 0, 100),
            world_cfg,
            scenarios_cfg,
            agent_cfg,
            experiments_cfg,
        )
        for v in ("A+", "C")
    ]
    rows = replay_rows(entries, experiments_cfg, False, world_cfg, scenarios_cfg, agent_cfg)
    assert [r["raw_score"] for r in rows] == [e["raw_score"] for e in entries]
    for r in rows:
        assert r["spend_total"] == pytest.approx(r["terms"]["spend_usd"])
        assert sum(r["spend_by_kind"].values()) == pytest.approx(r["spend_total"])
        assert len(r["daily_restriction"]) == world_cfg.episode_days


def test_test_seeds_are_refused_unless_explicitly_allowed(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    test_seed = experiments_cfg.seeds.test_first
    entry = _record(
        EpisodeKey(NO_ARM, "A+", "drought", "moderate", test_seed, 100),
        world_cfg,
        scenarios_cfg,
        agent_cfg,
        experiments_cfg,
    )
    with pytest.raises(HeldOutSeedsNotAllowedError):
        replay_rows([entry], experiments_cfg, False, world_cfg, scenarios_cfg, agent_cfg)
    rows = replay_rows([entry], experiments_cfg, True, world_cfg, scenarios_cfg, agent_cfg)
    assert rows[0]["seed"] == test_seed


def test_a_replay_that_does_not_match_stops(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    entry = _record(
        EpisodeKey(NO_ARM, "A+", "drought", "moderate", 0, 100),
        world_cfg,
        scenarios_cfg,
        agent_cfg,
        experiments_cfg,
    )
    with pytest.raises(ReplayMismatchError, match="replayed score"):
        replay_rows(
            [{**entry, "raw_score": entry["raw_score"] + 1e-9}],
            experiments_cfg,
            False,
            world_cfg,
            scenarios_cfg,
            agent_cfg,
        )


def test_llm_replay_is_cache_only(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
    tmp_path: Path,
) -> None:
    """A mock D episode recorded through a cache replays exactly from that cache; with an
    empty cache the replay raises CacheMissError instead of calling anything."""
    key = EpisodeKey("mock", "D", "drought", "moderate", 0, 100)
    cache = ResponseCache(tmp_path / "cache.jsonl")
    entry = _record(
        key,
        world_cfg,
        scenarios_cfg,
        agent_cfg,
        experiments_cfg,
        CachedClient(HeuristicMock(), cache),
    )
    replayed = CachedClient(CacheOnlyClient(), ResponseCache(tmp_path / "cache.jsonl"))
    rows = replay_rows(
        [entry], experiments_cfg, False, world_cfg, scenarios_cfg, agent_cfg, replayed
    )
    assert rows[0]["raw_score"] == entry["raw_score"] and rows[0]["variant"] == "D"
    empty = CachedClient(CacheOnlyClient(), ResponseCache(tmp_path / "empty.jsonl"))
    with pytest.raises(CacheMissError):
        replay_rows([entry], experiments_cfg, False, world_cfg, scenarios_cfg, agent_cfg, empty)


def test_contributions_sum_to_the_score(
    world_cfg: WorldConfig, experiments_cfg: ExperimentsConfig
) -> None:
    obj = Objective.from_config(world_cfg, experiments_cfg.objective)
    terms = {
        "unmet_essential_ml": 10.0,
        "unmet_discretionary_ml": 20.0,
        "curtailed_discretionary_ml": 300.0,
        "spend_usd": 1_000_000.0,
        "severe_shortage_days": 3.0,
        "satisfaction_loss": 0.2,
        "terminal_reserve_deficit_ml": 500.0,
    }
    assert sum(contributions(obj, terms).values()) == pytest.approx(obj.score(Terms(**terms)))


def test_spearman_and_pair_distribution() -> None:
    assert spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    eps = [
        {"variant": v, "family": "f", "seed": s, "mismatch": "moderate", "raw_score": x}
        for v, s, x in [
            *[("D", 0, 1.0), ("C", 0, 2.0), ("D", 1, 3.0), ("C", 1, 2.0)],
            *[("D", 2, 2.0), ("C", 2, 2.0), ("D", 3, 2.5), ("C", 3, 2.0)],
            *[("D", 4, 2.0), ("C", 4, 2.1), ("D", 5, 2.0), ("C", 5, 2.0)],
        ]
    ]
    text = "\n".join(pair_distribution(eps, {"f": 1.0}))
    assert "wins 2" in text and "losses 2" in text
