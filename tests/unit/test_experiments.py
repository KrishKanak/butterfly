"""Experiment harness and primary analysis (SPEC v0.4 §9): grid, seed guard, equivalence with
the direct episode loop, parallel = sequential, resume, episode time limit, cost-cap stop,
and the pre-registered statistics (stratified bootstrap, exact ties, sensitivity)."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.anthropic_client import HostedBackendFatalError
from agents.costs import CostCapReachedError
from agents.llm_clients import HeuristicMock, LLMClient, LLMRequest, LLMResponse
from agents.planner import EPISODE_TIMEOUT_REASON
from counterfactual.evaluate import Objective
from experiments.analysis import (
    IncompletePairingError,
    analyse,
    compare,
    markdown,
    paired,
    stratified_bootstrap_ci,
)
from experiments.analysis import main as analysis_main
from experiments.grid import (
    NO_ARM,
    EpisodeKey,
    HeldOutSeedsNotAllowedError,
    check_seeds,
    confirmation_seeds,
    expand,
    held_out_seeds,
    parse_seeds,
)
from experiments.policies import c_min_budget, rule_controller
from experiments.run import main as run_main
from experiments.runner import (
    EXIT_COST_CAP,
    EXIT_FATAL,
    EXIT_OK,
    RunContext,
    RunStore,
    run_all,
    run_one,
)
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig
from simulation.runner import make_episode, run_episode
from tests.llm_helpers import planner


def _ctx(
    world: WorldConfig,
    scen: ScenariosConfig,
    agent: AgentConfig,
    exp: ExperimentsConfig,
    client_for: Callable[[str], LLMClient] | None = None,
    timeout_s: float = 600.0,
    clock: Callable[[], float] | None = None,
) -> RunContext:
    ctx = RunContext(
        "t",
        world,
        scen,
        Objective.from_config(world, exp.objective),
        {NO_ARM: agent, "mock": agent},
        {NO_ARM: {}, "mock": {"model": agent.llm.model}},
        client_for or (lambda _arm: HeuristicMock()),
        timeout_s,
    )
    if clock is not None:
        ctx.clock = clock
    return ctx


# --------------------------------------------------------------------------- grid


def test_expand_runs_llm_variants_per_arm_and_budgets_only_for_c_and_d() -> None:
    keys = expand(["A", "B", "C", "D"], ["m1", "m2"], ["f"], ["moderate"], [0, 1], [25, 100])
    count = {v: sum(k.variant == v for k in keys) for v in "ABCD"}
    assert count == {"A": 2, "B": 4, "C": 4, "D": 8}
    assert all(k.arm == NO_ARM for k in keys if k.variant in "AC")
    assert {k.rollout_budget for k in keys if k.variant in "AB"} == {25}


def test_test_seeds_need_explicit_permission(experiments_cfg: ExperimentsConfig) -> None:
    exp = experiments_cfg
    assert parse_seeds("dev:1-2", exp) == (1, 2) and parse_seeds("test:0-1", exp) == (1000, 1001)
    check_seeds([0, 9], exp, allow_test_seeds=False)
    with pytest.raises(HeldOutSeedsNotAllowedError):
        check_seeds([0, 1000], exp, allow_test_seeds=False)
    check_seeds(held_out_seeds(exp), exp, allow_test_seeds=True)
    with pytest.raises(ValueError, match="neither"):
        check_seeds([500], exp, allow_test_seeds=True)


def test_confirmation_seeds_are_fresh_and_need_the_same_permission(
    experiments_cfg: ExperimentsConfig,
) -> None:
    """SPEC §9.1b: seeds 2000-2029, disjoint from dev and test seeds, behind the same opt-in."""
    exp = experiments_cfg
    confirm = confirmation_seeds(exp)
    assert confirm == tuple(range(2000, 2030))
    assert not set(confirm) & (set(exp.seeds.dev) | set(held_out_seeds(exp)))
    assert parse_seeds("confirm:0-1", exp) == (2000, 2001)
    assert parse_seeds("confirm", exp) == confirm
    with pytest.raises(HeldOutSeedsNotAllowedError):
        check_seeds([2000], exp, allow_test_seeds=False)
    check_seeds(confirm, exp, allow_test_seeds=True)
    with pytest.raises(ValueError, match="neither"):
        check_seeds([2030], exp, allow_test_seeds=True)
    with pytest.raises(ValueError, match="must not overlap"):
        exp.seeds.model_validate({**exp.seeds.model_dump(), "confirm_first": 1010})


def test_cli_refuses_test_seeds_and_too_small_c_budgets(
    world_cfg: WorldConfig, agent_cfg: AgentConfig, tmp_path: Path
) -> None:
    out = ["--out", str(tmp_path)]
    assert run_main(["--run-id", "x", "--variants", "A", "--seeds", "test:0", *out]) == 2
    assert c_min_budget(world_cfg, agent_cfg) == 60
    cmd = ["--run-id", "x", "--variants", "C", "--seeds", "dev:0", "--budgets", "50", *out]
    assert run_main(cmd) == 2
    assert not (tmp_path / "x").exists()


# --------------------------------------------------------------------------- runner


def test_harness_episodes_equal_the_direct_loop(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    ctx = _ctx(world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    obj = ctx.objective
    ep = make_episode(world_cfg, scenarios_cfg, "pipe_failure", "moderate", 1)
    a = run_episode(ep, rule_controller(world_cfg, agent_cfg))
    rec = run_one(EpisodeKey(NO_ARM, "A", "pipe_failure", "moderate", 1, 100), ctx)
    assert rec["raw_score"] == obj.score(obj.terms(a.records, a.final_state.spend_usd))
    pol = planner(ep, "D", HeuristicMock(), agent_cfg, world_cfg)
    d = run_episode(ep, pol)
    rec = run_one(EpisodeKey("mock", "D", "pipe_failure", "moderate", 1, 100), ctx)
    assert rec["raw_score"] == obj.score(obj.terms(d.records, d.final_state.spend_usd))
    assert rec["decision_records"] == [r.model_dump(mode="json") for r in pol.records]
    assert rec["config_hash"] == ep.config_hash and not rec["timed_out"]


def test_parallel_equals_sequential_and_resume_skips_done(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
    tmp_path: Path,
) -> None:
    keys = expand(["A+", "C", "D"], ["mock"], ["drought", "combined"], ["moderate"], [0, 1], [100])
    ctx = _ctx(world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    seq, par = RunStore(tmp_path / "seq"), RunStore(tmp_path / "par")
    assert run_all(keys, ctx, seq, workers=1).finished == len(keys) == 12
    assert run_all(keys, ctx, par, workers=4).finished == 12

    def scores(store: RunStore) -> dict[EpisodeKey, Any]:
        return {k: (r["raw_score"], r.get("decision_records")) for k, r in store.done().items()}

    assert scores(seq) == scores(par)
    assert run_all(keys, ctx, par, workers=4).finished == 0  # resume: nothing left
    assert len(par.episodes_path.read_text().splitlines()) == 12
    assert len(par.ledger(ctx.run_id)["sessions"]) == 2


def test_episode_time_limit_switches_to_a_plus_and_keeps_the_episode(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    ticks = itertools.count()
    ctx = _ctx(
        world_cfg,
        scenarios_cfg,
        agent_cfg,
        experiments_cfg,
        timeout_s=12.0,
        clock=lambda: float(next(ticks)),  # one second per check
    )
    rec = run_one(EpisodeKey("mock", "D", "drought", "moderate", 0, 100), ctx)
    recs = rec["decision_records"]
    day = rec["timed_out_day"]
    assert rec["timed_out"] and day is not None and day > 0
    before = [r for r in recs if r["day"] < day]
    after = [r for r in recs if r["day"] >= day]
    assert before and all(r["source"] == "llm" for r in before)
    assert after and all(r["fallback_reason"] == EPISODE_TIMEOUT_REASON for r in after)
    assert rec["timeout_fallbacks"] == len(after) and rec["decisions"] == len(recs)


class _CapAfter:
    """An LLM client that hits the cost cap after ``n`` replies (shared by all episodes)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.mock = HeuristicMock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self.n <= 0:
            raise CostCapReachedError("cap")
        self.n -= 1
        return self.mock.complete(request)


def test_cost_cap_stops_the_run_and_discards_the_unfinished_episode(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
    tmp_path: Path,
) -> None:
    client = _CapAfter(14 + 5)  # one B episode (14 calls) and part of the next
    keys = expand(["B"], ["mock"], ["drought"], ["moderate"], [0, 1, 2], [100])
    ctx = _ctx(world_cfg, scenarios_cfg, agent_cfg, experiments_cfg, client_for=lambda _a: client)
    store = RunStore(tmp_path / "r")
    out = run_all(keys, ctx, store, workers=1)
    assert out.code == EXIT_COST_CAP and out.finished == 1
    assert len(store.done()) == 1 and "cost cap" not in str(store.done())
    assert store.ledger("t")["sessions"][-1]["stop"].startswith("stopped cleanly")


class _BillingErrorAfter:
    """An LLM client whose account runs out of credit after ``n`` replies."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.calls = 0
        self.mock = HeuristicMock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self.n <= 0:
            raise HostedBackendFatalError("API error (HTTP 402): billing_error")
        self.n -= 1
        return self.mock.complete(request)


@pytest.mark.parametrize("workers", [1, 4])
def test_billing_error_stops_the_run_and_a_rerun_resumes_it(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
    tmp_path: Path,
    workers: int,
) -> None:
    """Out of credit mid-episode: the run stops (EXIT_FATAL), the unfinished episode is not
    written (no A+ fallback, retry or timeout is recorded for it), and rerunning resumes."""
    broke = _BillingErrorAfter(14 + 5)  # one B episode (14 calls) and part of the next
    keys = expand(["B"], ["mock"], ["drought"], ["moderate"], [0, 1, 2, 3, 4, 5], [100])
    ctx = _ctx(world_cfg, scenarios_cfg, agent_cfg, experiments_cfg, client_for=lambda _a: broke)
    store = RunStore(tmp_path / "r")
    out = run_all(keys, ctx, store, workers=workers)
    assert out.code == EXIT_FATAL and out.message is not None and "402" in out.message
    done = store.done()
    assert len(done) == out.finished < len(keys)
    # Every written episode is clean: no fallbacks, retries or timeouts from the failure.
    for rec in done.values():
        assert rec["fallbacks"] == 0 and rec["retried_calls"] == 0 and not rec["timed_out"]
    # It stopped at once: each worker hit the error once at most, no new episode started.
    assert broke.calls <= 14 + 5 + workers
    assert store.ledger("t")["sessions"][-1]["stop"].startswith("stopped: API error")
    # Credit topped up: the same command resumes and finishes the rest.
    ctx.client_for = lambda _a: HeuristicMock()
    again = run_all(keys, ctx, store, workers=workers)
    assert again.code == EXIT_OK and again.finished == len(keys) - out.finished
    assert set(store.done()) == set(keys)


def test_unexpected_errors_are_not_swallowed(
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
    tmp_path: Path,
) -> None:
    def broken(_arm: str) -> LLMClient:
        raise RuntimeError("bug")

    keys = expand(["B"], ["mock"], ["drought"], ["moderate"], [0], [100])
    ctx = _ctx(world_cfg, scenarios_cfg, agent_cfg, experiments_cfg, client_for=broken)
    with pytest.raises(RuntimeError, match="bug"):
        run_all(keys, ctx, RunStore(tmp_path / "r"), workers=2)


# --------------------------------------------------------------------------- analysis


def _ep(variant: str, family: str, seed: int, raw: float, **extra: Any) -> dict[str, Any]:
    return {
        "arm": "m" if variant in ("B", "D") else NO_ARM,
        "variant": variant,
        "family": family,
        "mismatch": "moderate",
        "seed": seed,
        "rollout_budget": 100,
        "raw_score": raw,
        "config_hash": f"{family}-{seed}",
        "decision_config_hash": "h",
        "timed_out": False,
        "terms": {"x": raw},
        **(_LLM_FIELDS if variant in ("B", "D") else {}),
        **extra,
    }


_LLM_FIELDS: dict[str, Any] = {
    "decisions": 14,
    "fallbacks": 0,
    "llm_calls": 42,
    "invalid_calls": 0,
    "retried_calls": 0,
    "attempt_timeouts": 0,
    "attempts": 42,
    "input_tokens": 1,
    "cache_write_tokens": 0,
    "cache_read_tokens": 0,
    "output_tokens": 1,
    "wall_s": 1.0,
    "cost_usd": 0.0,
    "unconfirmed_usd": 0.0,
    "rollouts_used": 400,
}


def test_bootstrap_is_stratified_by_family_and_reproducible(
    experiments_cfg: ExperimentsConfig,
) -> None:
    cfg = experiments_cfg.analysis
    diffs = {"a": np.array([0.1, 0.2, 0.3]), "b": np.array([-1.0, -2.0])}
    got = stratified_bootstrap_ci(diffs, cfg, 7)
    assert got == stratified_bootstrap_ci(diffs, cfg, 7)
    # Reference: resample within each family (fixed sizes), pooled mean, percentile interval.
    rng = np.random.default_rng(7)
    sums = np.zeros(cfg.bootstrap_resamples)
    for f in ("a", "b"):
        idx = rng.integers(0, len(diffs[f]), size=(cfg.bootstrap_resamples, len(diffs[f])))
        sums += diffs[f][idx].sum(axis=1)
    assert got == tuple(float(q) for q in np.quantile(sums / 5, [0.025, 0.975]))
    # Family b's two values (-1, -2) always contribute 2 draws: the pooled mean stays in
    # [ (3*0.1 + 2*-2)/5, (3*0.3 + 2*-1)/5 ].
    assert -0.74 - 1e-12 <= got[0] <= got[1] <= -0.22 + 1e-12


def test_compare_counts_exact_ties_and_normalizes_per_family(
    experiments_cfg: ExperimentsConfig,
) -> None:
    x = {
        ("a", 0): _ep("D", "a", 0, 1.0),
        ("a", 1): _ep("D", "a", 1, 2.0),
        ("b", 0): _ep("D", "b", 0, 3.0),
    }
    y = {
        ("a", 0): _ep("C", "a", 0, 1.0),
        ("a", 1): _ep("C", "a", 1, 3.0),
        ("b", 0): _ep("C", "b", 0, 2.0),
    }
    c = compare(x, y, {"a": 2.0, "b": 4.0}, experiments_cfg.analysis, 0)
    assert (c.wins, c.ties, c.losses) == (1, 1, 1)
    assert c.mean_diff == pytest.approx((0.0 - 0.5 + 0.25) / 3)
    assert c.mean_raw_diff == pytest.approx((0.0 - 1.0 + 1.0) / 3)


def test_pairing_must_be_complete_and_on_the_same_world(experiments_cfg: ExperimentsConfig) -> None:
    x = {("a", 0): _ep("D", "a", 0, 1.0), ("a", 1): _ep("D", "a", 1, 1.0)}
    y = {("a", 0): _ep("C", "a", 0, 1.0)}
    with pytest.raises(IncompletePairingError):
        paired(x, y, allow_incomplete=False)
    _, _, missing = paired(x, y, allow_incomplete=True)
    assert missing == [("a", 1)]
    bad = {("a", 0): _ep("C", "a", 0, 1.0, config_hash="other")}
    with pytest.raises(ValueError, match="different world"):
        paired({("a", 0): x[("a", 0)]}, bad, allow_incomplete=False)


def test_sensitivity_drops_timed_out_pairs(experiments_cfg: ExperimentsConfig) -> None:
    eps = [
        _ep("D", "a", 0, 1.0),
        _ep("D", "a", 1, 5.0, timed_out=True),
        _ep("C", "a", 0, 2.0),
        _ep("C", "a", 1, 2.0),
    ]
    out = analyse(eps, experiments_cfg, ["a"], "m", "moderate", 100, [0, 1], ref={"a": 1.0})
    assert out["primary"]["n"] == 2 and out["primary"]["mean_diff"] == pytest.approx(1.0)
    sens = out["sensitivity_without_timed_out"]
    assert sens["n"] == 1 and sens["mean_diff"] == pytest.approx(-1.0)
    assert out["timed_out_pairs"] == [["a", 1]]
    assert out["seed_set"].startswith("dev")
    assert out["per_family"]["a"]["raw_mean"] == {"D": 3.0, "C": 2.0}


@pytest.mark.parametrize(
    "names",
    [
        ["archived_transport_fallbacks.jsonl"],
        ["episodes.jsonl.bak-before-archive"],
        ["episodes.jsonl", "archived_transport_fallbacks.jsonl"],  # even alongside a live file
    ],
)
def test_analysis_refuses_archives_and_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)  # the analysis writes results/analysis/ under the cwd
    paths: list[str] = []
    for name in names:
        (tmp_path / name).write_text(json.dumps(_ep("D", "a", 0, 1.0)) + "\n")
        paths.append(str(tmp_path / name))
    assert analysis_main([*paths, "--name", "x", "--seeds", "dev:0"]) == 2
    assert not (tmp_path / "results").exists()  # refused before anything is computed or written


def test_analysis_lists_every_git_commit_in_the_input(experiments_cfg: ExperimentsConfig) -> None:
    """All lines count, including ones outside the analysed pairs (here: A+ and a B line)."""
    v1, v2 = {"git_commit": "aaa", "git_dirty": False}, {"git_commit": "bbb", "git_dirty": False}
    eps = [
        _ep("D", "a", 0, 1.0, **v1),
        _ep("D", "a", 1, 1.0, **v2),
        _ep("C", "a", 0, 2.0, **v1),
        _ep("C", "a", 1, 2.0, **v1),
        _ep("A+", "a", 0, 2.0, git_commit="ccc", git_dirty=True),
        _ep("B", "a", 0, 2.0, **v2),
    ]
    out = analyse(eps, experiments_cfg, ["a"], "m", "moderate", 100, [0, 1], ref={"a": 1.0})
    assert out["input_code_versions"] == [
        {"git_commit": "aaa", "lines": 3, "dirty_lines": 0},
        {"git_commit": "bbb", "lines": 2, "dirty_lines": 0},
        {"git_commit": "ccc", "lines": 1, "dirty_lines": 1},
    ]
    text = markdown(out)
    assert "`aaa`: 3 lines, 0 from a dirty tree" in text and "`ccc`: 1 lines, 1 from" in text
