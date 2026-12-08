"""Expected Results-page text (replay/expected.py): formatting rules and page content."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from replay.bundle import Inputs, display_settings
from replay.expected import (
    MINUS,
    action_text,
    console_main,
    expected,
    expected_city,
    expected_console,
    expected_timeline,
    expected_world,
    fan_plans,
    fixed,
    grouped,
    musd,
    pct,
    readout_days,
    seqsum,
    signed,
)
from replay.fixture import write
from replay.schema import WebCandidate
from simulation.config import (
    AgentConfig,
    ExperimentsConfig,
    ScenariosConfig,
    WorldConfig,
    load_experiments,
)
from tests.unit.test_replay_export import _export, recorded  # pyright: ignore[reportPrivateUsage]

__all__ = ["recorded"]  # the module-scoped fixture, shared with the exporter tests


def test_rounding_is_half_up_on_the_exact_binary_value() -> None:
    # Same rule as JavaScript's toFixed (web/src/lib/format.test.ts checks the same cases).
    assert fixed(0.125, 2) == "0.13"  # an exact tie rounds up
    assert fixed(1.005, 2) == "1.00"  # 1.005 is stored just below the tie
    assert fixed(2.5, 0) == "3"


def test_signs_and_units() -> None:
    assert signed(0.01234, 4) == "+0.0123"
    assert signed(-0.02754, 4) == f"{MINUS}0.0275"
    assert signed(-0.00001, 4) == "0.0000"  # rounds to zero: no sign
    assert musd(903333.33, 2) == "+$0.90M"
    assert pct(96 / 1106, 1) == "8.7%"


def _inputs(paths: dict[str, Path]) -> Inputs:
    return Inputs(
        paths["primary"],
        paths["confirm"],
        paths["secondary"],
        {"none": paths["levels-none"], "severe": paths["levels-severe"]},
        [paths["ledger-a"], paths["ledger-b"]],
        fixture=True,
    )


def test_page_content_from_the_fixture(tmp_path: Path) -> None:
    exp = load_experiments()
    small = exp.grid.secondary_model
    out = expected(_inputs(write(tmp_path)), display_settings(), None, small)
    assert out["worlds-empty"] == "No episodes exported."
    assert {f"h{n}-verdict" for n in range(1, 7)} <= set(out)
    assert out["h2-verdict"] == "Not supported" and out["h1-verdict"] == "Supported"
    caveats = {k for k in out if k.endswith("-caveat")}
    # Exactly the comparisons that involve the secondary model carry the fallback caveat.
    assert caveats == {
        "sec-secondary_D-secondary_B-caveat",
        "sec-secondary_D-primary_B-caveat",
        "sec-secondary_D-C-caveat",
        "sec-secondary_D-primary_D-caveat",
    }
    assert all(out[k].startswith(f"{small} D fell back") for k in caveats)
    assert out["level-moderate-seeds"] == "test seeds"
    assert out["level-none-seeds"] == "confirmation seeds"
    assert out["spend-fixture-a-billed"] == "$10.25"
    assert any(k.startswith(f"rate-{small}-D-") for k in out)  # Haiku rows in the cost table


def test_exported_worlds_are_listed_by_role(tmp_path: Path) -> None:
    exp = load_experiments()
    index = {
        "episodes": [
            {"family": "drought", "seed": 1015, "roles": ["largest_loss"], "variant": "D"},
            {"family": "drought", "seed": 1015, "roles": ["largest_loss"], "variant": "C"},
            {"family": "drought", "seed": 1005, "roles": ["median", "largest_win"], "variant": "D"},
        ]
    }
    out = expected(_inputs(write(tmp_path)), display_settings(), index, exp.grid.secondary_model)
    assert out["world-drought-largest_loss"] == "seed 1015"
    assert out["world-drought-median"] == out["world-drought-largest_win"] == "seed 1005"
    assert "worlds-empty" not in out


def test_console_text_comes_from_the_full_export(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    full = _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    rc = experiments_cfg.replay
    out = expected_console(full, display_settings(), rc.score_decimals)
    assert full.agent is not None
    assert out["c-decisions"] == str(len(full.agent.decisions))
    assert out["c-score"] == fixed(full.meta.raw_score, rc.score_decimals)
    first = full.decisions[0]
    k = f"c-d{first.day}"
    assert out[f"{k}-gate"] in ("accepted", "rejected")
    for c in first.candidates:
        assert out[f"{k}-{c.plan_id}-mean"] == fixed(c.mean_score, rc.score_decimals)
        assert out[f"{k}-{c.plan_id}-status"] == ("chosen" if c.chosen else "not chosen")
    # Exactly one chosen candidate wherever the decision simulated plans.
    for d in full.decisions:
        if d.candidates:
            chosen = [x for x in out if x.startswith(f"c-d{d.day}-") and out[x] == "chosen"]
            assert len(chosen) == 1
    with pytest.raises(ValueError, match="B or D"):
        expected_console(
            _export(recorded["C"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg),
            display_settings(),
            rc.score_decimals,
        )


def test_grouped_and_seqsum() -> None:
    # Same cases as web/src/lib/format.test.ts.
    assert grouped(12000, 1) == "12,000.0"
    assert grouped(1999.96, 1) == "2,000.0"
    assert grouped(1234567.891, 0) == "1,234,568"
    assert seqsum([0.1, 0.2, 0.3]) == 0.1 + 0.2 + 0.3


def test_world_text_comes_from_the_actual_history(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    for variant in ("A+", "C", "D"):
        full = _export(recorded[variant], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        out = expected_world(full, display_settings())
        days = full.actual.days
        assert sum(k.startswith("w-day-") and k.endswith("-storage") for k in out) == len(days)
        md = experiments_cfg.replay.world_ml_decimals
        assert out[f"w-day-{days[-1].day}-storage"] == grouped(days[-1].storage_ml, md)
        assert out["w-final-storage"] == f"{grouped(days[-1].storage_ml, md)} ML"
        assert out["w-capacity"] == f"{grouped(full.meta.capacity_ml, md)} ML"
        assert len([k for k in out if k.startswith("w-dist-")]) == 4 * len(full.meta.district_ids)
        # Hidden truth: present, and only under its own w-h- ids.
        assert out["w-h-level"] == full.hidden_truth.mismatch["level"]
        assert {k for k in out if k.startswith("w-h-")} >= {"w-h-failure", "w-h-surge"}
        # Nothing hypothetical: no candidate or sample values on the World page.
        assert not any(k.startswith("c-") for k in out)


def test_timeline_text_covers_every_decision_and_readout(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    rc = experiments_cfg.replay
    for variant in ("C", "D"):
        full = _export(recorded[variant], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        out = expected_timeline(full, display_settings(), rc)
        tree = cast(dict[str, str], out["tree"])
        decisions = cast(dict[str, dict[str, Any]], out["decisions"])
        assert sorted(int(d) for d in decisions) == [d.day for d in full.decisions]
        for dec in full.decisions:
            assert tree[f"t-node-{dec.day}-plans"] == f"{len(dec.candidates)} plans"
            panel = decisions[str(dec.day)]["panel"]
            readouts = decisions[str(dec.day)]["readouts"]
            if not dec.candidates:
                assert "t-dec-empty" in panel and not readouts
                continue
            # Every candidate is in the table; the fans are the best k plus the chosen plan.
            assert sum(k.endswith("-status") for k in panel) == len(dec.candidates)
            assert list(readouts) == [
                str(d) for d in readout_days(dec.day, full.actual.days[-1].day)
            ]
            first = readouts[str(dec.day)]
            fans = {k[len("t-r-") : -len("-storage")] for k in first if k.endswith("-storage")}
            fans.discard("actual")
            assert len(fans) == min(rc.timeline_fan_plans, len(dec.candidates))
            chosen = [c.plan_id for c in dec.candidates if c.chosen]
            assert set(chosen) <= fans
            # On the decision day nothing has been spent since the decision.
            assert first["t-r-actual-spend"].startswith("$")


def test_fan_plans_always_include_the_chosen_plan() -> None:
    def cand(pid: str, mean: float, chosen: bool = False) -> WebCandidate:
        return WebCandidate(
            plan_id=pid,
            chosen=chosen,
            n_samples=1,
            mean_score=mean,
            p10_score=mean,
            p90_score=mean,
            first_day=0,
            bands=None,
            examples=[],
        )

    cands = [cand("a", 0.1), cand("b", 0.2), cand("c", 0.3), cand("z", 0.9, chosen=True)]
    assert [c.plan_id for c in fan_plans(cands, 2)] == ["a", "z"]
    assert [c.plan_id for c in fan_plans(cands, 5)] == ["a", "b", "c", "z"]
    assert action_text({"kind": "order_import", "volume_ml": 300.0, "days": 30}) == (
        "order_import volume_ml=300 days=30"
    )


def test_city_text_covers_every_day_and_runs_totals_left_to_right(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    full = _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    out = expected_city(full, display_settings())
    days = full.actual.days
    assert list(out) == [str(d.day) for d in days]
    last = out[str(days[-1].day)]
    total = 0.0
    for d in days:
        total += d.unmet_essential_ml
    assert last["r-D-unmet-cum"] == f"{grouped(total, 1)} ML"
    for d in days:
        t = out[str(d.day)]
        assert t["r-D-restriction"] == f"level {d.restriction}"
        assert t["r-D-budget"].startswith("$")
        assert set(t) >= {f"r-D-dist-{x}" for x in full.meta.district_ids}
    # A pipe failure is reported from the day it happened in the actual history, never before.
    first = next((d.day for d in days if d.failure_event), None)
    for d in days:
        want = "none yet" if first is None or d.day < first else f"since day {first}"
        assert out[str(d.day)]["r-D-failure"] == want


def test_console_main_creates_its_output_folder_on_a_fresh_checkout(
    tmp_path: Path,
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> None:
    # Regression: CI starts without web/e2e/generated/ (git-ignored), and the writer must make it.
    full_dir = tmp_path / "full"
    (full_dir / "episodes").mkdir(parents=True)
    full = _export(recorded["D"], world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
    (full_dir / "episodes" / "ep-D.json").write_text(full.model_dump_json())
    (full_dir / "index.json").write_text(
        json.dumps({"episodes": [{"file": "episodes/ep-D.json", "variant": "D"}]})
    )
    out = tmp_path / "not" / "yet" / "expected-console.json"
    console_main(full_dir, out)
    for name in ("console", "world", "timeline", "city"):
        assert (out.parent / f"expected-{name}.json").exists()
