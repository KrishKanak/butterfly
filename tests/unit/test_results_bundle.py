"""Results bundle (replay/bundle.py): every number points at the field it was copied from."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.analysis import analyse
from experiments.secondary import secondary
from replay.bundle import build, iter_leaves, load_source, pointer, resolve, verify
from simulation.config import ExperimentsConfig
from tests.unit.test_secondary import _grid  # pyright: ignore[reportPrivateUsage]


def _confirm_doc() -> dict[str, Any]:
    hyp = {
        "hypothesis": "H1: none a D - C > 0",
        "number": 1,
        "level": "none",
        "family": "a",
        "x": "D",
        "y": "C",
        "direction": "gt",
        "pairs": 3,
        "mean_diff": 0.1,
        "ci_low": 0.05,
        "ci_high": 0.2,
        "p_one_sided": 0.01,
        "holm_adjusted_p": 0.06,
        "supported": False,
        "x_wins": 0,
        "ties": 0,
        "x_losses": 3,
    }
    return {
        "seed_set": "confirmation",
        "arm": "m",
        "config": {"alpha": 0.05},
        "hypotheses": [hyp],
        "mechanisms": {
            "M1": {
                "none": {
                    "pairs": 3,
                    "mean_spend_diff_usd": 1e5,
                    "ci_low_usd": 0.0,
                    "ci_high_usd": 2e5,
                    "d_spends_more": True,
                }
            },
            "M2": {
                "none": {
                    "mean_restriction_before_surge": {"A+": 3.0, "C": 2.0, "D": 1.0},
                    "order_aplus_gt_c_gt_d": True,
                }
            },
            "M3": {"none": {"pairs": 3, "c_wins": 2, "d_wins": 1, "ties": 0, "p_one_sided": 0.5}},
        },
        "d_fallbacks": {"none": 0},
        "input_code_versions": [{"git_commit": "abc", "lines": 9, "dirty_lines": 0}],
    }


@pytest.fixture
def sources(experiments_cfg: ExperimentsConfig, tmp_path: Path) -> dict[str, Path]:
    eps = _grid(experiments_cfg)
    ref = {"a": 1.0, "b": 4.0}
    seeds = sorted({e["seed"] for e in eps})
    big = experiments_cfg.grid.primary_model
    primary = analyse(eps, experiments_cfg, ["a", "b"], big, "moderate", 100, seeds, ref=ref)
    sec = secondary(eps, experiments_cfg, ["a", "b"], "moderate", 100, ref=ref)
    docs: dict[str, Any] = {
        "primary": primary,
        "confirm": _confirm_doc(),
        "secondary": sec,
        "ledger": {"run_id": "r", "spent_usd": 10.5, "unconfirmed_usd": 2.25},
    }
    out: dict[str, Path] = {}
    for name, doc in docs.items():
        out[name] = tmp_path / f"{name}.json"
        out[name].write_text(json.dumps(doc))
    return out


def _bundle(sources: dict[str, Path]) -> dict[str, Any]:
    return build(
        sources["primary"], sources["confirm"], sources["secondary"], {"r": sources["ledger"]}
    )


def test_pointer_round_trips_escaped_keys() -> None:
    doc = {"a/b": {"c~d": [10, 20]}, "A+": 3}
    assert resolve(doc, pointer(["a/b", "c~d", 1])) == 20
    assert resolve(doc, pointer(["A+"])) == 3


def test_every_number_matches_its_source(sources: dict[str, Path]) -> None:
    bundle = _bundle(sources)
    leaves = list(iter_leaves(bundle))
    assert len(leaves) > 100
    assert verify(bundle, lambda p: Path(p).read_bytes()) == len(leaves)
    # Spot checks against the source documents themselves.
    prim = json.loads(sources["primary"].read_text())
    assert bundle["primary"]["overall"]["mean_diff"] == {
        "v": prim["primary"]["mean_diff"],
        "src": "primary#/primary/mean_diff",
    }
    assert (
        bundle["primary"]["per_family"]["a"]["normalized_mean"]["A+"]["v"]
        == (prim["per_family"]["a"]["normalized_mean"]["A+"])
    )
    billed = bundle["spend"][0]["billed_usd"]
    assert billed["v"] == pytest.approx(8.25) and billed["derived"] == "difference"
    assert bundle["secondary"]["label"]["v"].startswith("SECONDARY")
    assert bundle["confirm"]["hypotheses"][0]["supported"]["v"] is False


def test_a_tampered_number_or_changed_source_is_caught(sources: dict[str, Path]) -> None:
    bundle = _bundle(sources)
    bundle["primary"]["overall"]["mean_diff"]["v"] += 1e-9
    with pytest.raises(ValueError, match="bundle has"):
        verify(bundle, lambda p: Path(p).read_bytes())
    bundle = _bundle(sources)
    sources["ledger"].write_text(json.dumps({"run_id": "r", "spent_usd": 99, "unconfirmed_usd": 0}))
    with pytest.raises(ValueError, match="changed since"):
        verify(bundle, lambda p: Path(p).read_bytes())


def test_only_single_values_are_bundled(sources: dict[str, Path]) -> None:
    src = load_source("primary", sources["primary"])
    with pytest.raises(TypeError, match="not a single value"):
        src.leaf("per_family")
    with pytest.raises(KeyError):
        src.leaf("no_such_field")
