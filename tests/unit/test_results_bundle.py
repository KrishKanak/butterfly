"""Results bundle (replay/bundle.py): every number points at the field it was copied from."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from replay.bundle import (
    Inputs,
    build,
    display_settings,
    iter_leaves,
    load_source,
    pointer,
    resolve,
    verify,
)
from replay.fixture import write


@pytest.fixture
def sources(tmp_path: Path) -> dict[str, Path]:
    return write(tmp_path)


def _bundle(sources: dict[str, Path]) -> dict[str, Any]:
    inputs = Inputs(
        sources["primary"],
        sources["confirm"],
        sources["secondary"],
        {"none": sources["levels-none"], "severe": sources["levels-severe"]},
        [sources["ledger-a"], sources["ledger-b"]],
        fixture=True,
    )
    return build(inputs, display_settings())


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
        bundle["primary"]["per_family"]["drought"]["normalized_mean"]["A+"]["v"]
        == (prim["per_family"]["drought"]["normalized_mean"]["A+"])
    )
    billed = bundle["spend"][0]["billed_usd"]
    assert billed["v"] == pytest.approx(10.25) and billed["derived"] == "difference"
    assert bundle["fixture"] is True and set(bundle["levels"]) == {"none", "severe"}
    assert bundle["levels"]["none"]["seed_set"]["v"] == "confirmation"
    assert bundle["secondary"]["label"]["v"].startswith("SECONDARY")
    assert bundle["confirm"]["hypotheses"][1]["supported"]["v"] is False


def test_a_tampered_number_or_changed_source_is_caught(sources: dict[str, Path]) -> None:
    bundle = _bundle(sources)
    bundle["primary"]["overall"]["mean_diff"]["v"] += 1e-9
    with pytest.raises(ValueError, match="bundle has"):
        verify(bundle, lambda p: Path(p).read_bytes())
    bundle = _bundle(sources)
    sources["ledger-a"].write_text(
        json.dumps({"run_id": "r", "spent_usd": 9, "unconfirmed_usd": 0})
    )
    with pytest.raises(ValueError, match="changed since"):
        verify(bundle, lambda p: Path(p).read_bytes())


def test_only_single_values_are_bundled(sources: dict[str, Path]) -> None:
    src = load_source("primary", sources["primary"])
    with pytest.raises(TypeError, match="not a single value"):
        src.leaf("per_family")
    with pytest.raises(KeyError):
        src.leaf("no_such_field")
