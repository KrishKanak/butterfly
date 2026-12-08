"""Expected Results-page text (replay/expected.py): formatting rules and page content."""

from __future__ import annotations

from pathlib import Path

from replay.bundle import Inputs, display_settings
from replay.expected import MINUS, expected, fixed, musd, pct, signed
from replay.fixture import write
from simulation.config import load_experiments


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
