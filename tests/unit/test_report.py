"""The write-up renderer (replay/report.py): every number has a source, or rendering fails."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from replay import report
from replay.report import Context, ReportError, bare_numbers, render

MINUS = chr(0x2212)
DISPLAY = {
    "diff_decimals": 4,
    "norm_decimals": 3,
    "p_decimals": 4,
    "usd_decimals": 2,
    "pct_decimals": 1,
    "seconds_decimals": 1,
}


def leaf(v: Any) -> dict[str, Any]:
    return {"v": v, "src": "primary#/x"}


BUNDLE: dict[str, Any] = {
    "sources": {"primary": {"path": "results/analysis/p.json", "sha256": "ab" * 32}},
    "primary": {
        "rollout_budget": leaf(100),
        "overall": {
            "n": leaf(120),
            "mean_diff": leaf(0.0123512),
            "ci_low": leaf(-0.0275017),
            "ci_high": leaf(0.0453708),
            "wins": leaf(40),
            "ties": leaf(2),
            "losses": leaf(78),
        },
    },
    "confirm": {
        "alpha": leaf(0.05),
        "hypotheses": [
            {
                "number": leaf(1),
                "supported": leaf(True),
                "x_wins": leaf(5),
                "ties": leaf(0),
                "x_losses": leaf(25),
                "ci_low": leaf(0.03),
                "ci_high": leaf(0.06),
            },
            {
                "number": leaf(2),
                "supported": leaf(False),
                "x_wins": leaf(14),
                "ties": leaf(0),
                "x_losses": leaf(16),
                "ci_low": leaf(-0.01),
                "ci_high": leaf(0.05),
            },
        ],
        "M1": {"none": {"ci_low_usd": leaf(616666.7), "ci_high_usd": leaf(1183333.3)}},
    },
    "spend": [
        {"run_id": leaf("grid-v04"), "billed_usd": {"v": 27.0874, "derived": "difference"}},
        {"run_id": leaf("confirm-v04"), "billed_usd": leaf(37.9073)},
    ],
}


def episode(
    variant: str, arm: str, rollouts: list[int] | None = None, reasons: list[str] | None = None
) -> str:
    recs: list[dict[str, Any]] = [
        {"rollouts_used": r, "fallback_reason": None} for r in (rollouts or [])
    ]
    recs += [{"rollouts_used": 0, "fallback_reason": r} for r in (reasons or [])]
    return json.dumps({"variant": variant, "arm": arm, "decision_records": recs})


FILES: dict[str, str] = {
    "results/experiments/grid-v04/episodes.jsonl": "\n".join(
        [
            episode("A", "-"),
            episode("C", "-"),
            episode("B", "claude-sonnet-5-5"),
            episode("D", "claude-sonnet-5-5", [40, 60, 50]),
            episode("D", "claude-haiku-5-5", [70], ["invalid output: x", "time limit"]),
            episode("B", "claude-haiku-5-5", [], ["invalid output: y"]),
            episode("D", "mock", [90]),
        ]
    )
    + "\n",
    "results/experiments/grid-v04/ledger.json": json.dumps(
        {"spent_usd": 39.645, "unconfirmed_usd": 12.558}
    ),
    "results/hosted/pilot-3b/ledger.json": json.dumps({"spent_usd": 2.9598}),
    "results/probe_3b/p.json": json.dumps({"spent_usd": 0.2957, "arms": [1]}),
    "config/experiments.yaml": (
        "seeds:\n  test_first: 1000\n  test_per_family: 30\n"
        "analysis:\n  ci_level: 0.95\n  bootstrap_resamples: 10000\n"
    ),
}


def ctx() -> Context:
    def read(rel: str) -> str:
        if rel not in FILES:
            raise FileNotFoundError(rel)
        return FILES[rel]

    return Context(BUNDLE, DISPLAY, read, lambda ref: "2026-12-05")


def one(text: str) -> str:
    """Render one line and drop the generated note and the source appendix."""
    out = render(text, ctx())
    return out.removeprefix(report.GENERATED_NOTE).split("\n## Source files")[0].strip()


# --- numbers without a source ---


@pytest.mark.parametrize(
    "text",
    [
        "30 seeds",
        f"{MINUS}0.297",
        "-0.297",
        "2000\u20132029",
        "a 95% interval",
        "cost $1.50",
        "x 1,106",
    ],
)
def test_bare_numbers_are_flagged(text: str) -> None:
    assert bare_numbers(text), text
    with pytest.raises(ReportError, match="numbers without a source"):
        render(text, ctx())


@pytest.mark.parametrize(
    "text",
    [
        "H1 and M3",
        "SPEC §9.1b",
        "v0.4.2 and prereg-v04.1",
        "the 2D site",
        "model claude-sonnet-5-5",
        "Claude Sonnet 5.5 and Claude Haiku 5.5",
        "code `x = 30` here",
        "```\npython -m run --seeds 0-29\n```",
        "<!-- 42 -->",
        "[link](docs/a-1.md#2)",
        "{{b:/primary/overall/n}} worlds",
    ],
)
def test_identifiers_code_comments_and_placeholders_are_not_numbers(text: str) -> None:
    assert bare_numbers(text) == []


def test_bare_number_report_names_the_line() -> None:
    with pytest.raises(ReportError, match="line 2: '30'"):
        render("fine\nthen 30 seeds\n", ctx())


# --- formats ---


def test_formats_match_the_site() -> None:
    assert one("{{b:/primary/overall/mean_diff|diff}}") == "+0.0124"
    assert one("{{b:/primary/overall/ci_low|diff}}") == f"{MINUS}0.0275"
    assert one("{{ci:b:/primary/overall}}") == f"[{MINUS}0.0275, +0.0454]"
    assert one("{{wtl:b:/primary/overall}}") == "40 / 2 / 78"
    assert one("{{b:/primary/overall/mean_diff|norm}}") == "0.012"
    assert one("{{b:/primary/overall/n}}") == "120"
    assert one("{{b:/confirm/alpha|plain}}") == "0.05"
    assert one("{{b:/confirm/alpha|p}}") == "0.0500"
    assert one("{{cfg:experiments:analysis.ci_level|pctint}}") == "95%"
    assert one("{{cfg:experiments:analysis.bootstrap_resamples}}") == "10,000"
    assert one("{{ci:b:/confirm/M1/none|musd}}") == "[+$0.62M, +$1.18M]"


def test_verdicts_come_from_the_boolean() -> None:
    assert one("{{b:/confirm/hypotheses/@number=1/supported|verdict}}") == "Supported"
    assert one("{{b:/confirm/hypotheses/@number=2/supported|verdict}}") == "**Not supported**"
    assert one("{{wtl:b:/confirm/hypotheses/@number=2}}") == "14 / 0 / 16"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("{{b:/primary/overall/mean_diff}}", "not an integer; give a format"),
        ("{{b:/confirm/hypotheses/@number=1/supported}}", "verdict format"),
        ("{{b:/primary/overall/n|verdict}}", "non-boolean"),
        ("{{b:/primary/overall/mean_diff|int}}", "non-integer"),
        ("{{b:/primary/overall/mean_diff|pctint}}", "whole percentage"),
        ("{{b:/primary/overall/n|bogus}}", "unknown format"),
    ],
)
def test_bad_formats_fail(text: str, match: str) -> None:
    with pytest.raises(ReportError, match=match):
        one(text)


# --- sources ---


def test_selectors_pick_exactly_one_element() -> None:
    assert one("{{b:/spend/@run_id=confirm-v04/billed_usd|usd}}") == "$37.91"
    assert one("{{b:/spend/@run_id=grid-v04/billed_usd|usd}}") == "$27.09"  # derived leaf
    with pytest.raises(ReportError, match="matched 0"):
        one("{{b:/spend/@run_id=nope/billed_usd|usd}}")
    with pytest.raises(ReportError, match="matched 2"):
        one("{{b:/confirm/hypotheses/@ties=0/number}}")


@pytest.mark.parametrize(
    "text",
    [
        "{{b:/primary/missing}}",
        "{{b:/primary/overall}}",  # not a single value
        "{{nope:x}}",
        "{{hosted:unknown-run}}",
        "{{json:config/experiments.yaml#/seeds}}",  # json only reads results/
        "{{json:results/../x.json#/a}}",
        "{{json:results/probe_3b/p.json#/arms}}",  # not a single value
        "{{ratio(b:/primary/overall/n, b:/primary/overall/ties, b:/primary/overall/wins)}}",
        "{{git:hash:prereg-v04}}",
        "{{seeds:dev}}",
        "{{ci:hosted:grid-v04}}",
    ],
)
def test_unresolvable_sources_fail(text: str) -> None:
    with pytest.raises(ReportError):
        one(text)


def test_ledgers_counts_and_rollouts_come_from_run_files() -> None:
    assert one("{{ledger:grid-v04|usd}}") == "$27.09"  # spent - unconfirmed
    assert one("{{ledger:pilot-3b|usd}}") == "$2.96"  # older ledgers have no unconfirmed field
    assert one("{{hosted:grid-v04}}") == "4"  # B and D on hosted models; mock arms excluded
    assert one("{{episodes:grid-v04}}") == "7"
    assert one("{{fallbacks:grid-v04:claude-haiku-5-5}}") == "3"
    assert one("{{fallbacks:grid-v04:claude-haiku-5-5:invalid output}}") == "2"
    assert one("{{fallbacks:grid-v04:claude-sonnet-5-5}}") == "0"
    assert one("{{maxrollouts:grid-v04:claude-sonnet-5-5}}") == "60"
    assert one("{{maxrollouts:grid-v04:claude-haiku-5-5}}") == "70"
    with pytest.raises(ReportError, match="no D decisions"):
        one("{{maxrollouts:grid-v04:claude-opus-5-5}}")


def test_arithmetic_config_seeds_json_and_git() -> None:
    assert one("{{sum(ledger:grid-v04, json:results/probe_3b/p.json#/spent_usd)|usd}}") == "$27.38"
    assert one("{{ratio(b:/primary/overall/wins, b:/primary/overall/n)|pct}}") == "33.3%"
    assert one("{{max(b:/primary/overall/wins, b:/primary/overall/losses)}}") == "78"
    assert one("{{min(b:/primary/overall/wins, b:/primary/overall/losses)}}") == "40"
    assert one("{{seeds:test}}") == "1000\u20131029"
    assert one("{{git:date:prereg-v04}}") == "2026-12-05"


def test_output_lists_every_source_file_with_its_hash() -> None:
    out = render("{{ledger:grid-v04|usd}} and {{b:/primary/overall/n}}", ctx())
    assert out.startswith(report.GENERATED_NOTE)
    rel = "results/experiments/grid-v04/ledger.json"
    digest = hashlib.sha256(FILES[rel].encode()).hexdigest()
    assert f"| `{rel}` | `{digest}` |" in out
    assert f"| `results/analysis/p.json` | `{'ab' * 32}` |" in out


def test_template_comment_is_dropped_from_the_output() -> None:
    out = render("<!-- 1 notes -->\n# Title {{b:/primary/overall/n}}\n", ctx())
    assert "notes" not in out
    assert "# Title 120" in out


# --- the real report (local only: results/ is not in the repository) ---


@pytest.mark.skipif(
    not (report.REPO / "results" / "analysis" / "primary-v04.json").exists(),
    reason="needs the local results files",
)
def test_committed_report_is_what_the_template_renders() -> None:
    assert report.main(["--check"]) == 0


def test_template_has_no_number_without_a_source() -> None:
    assert bare_numbers(Path(report.TEMPLATE).read_text()) == []


# --- the README's generated finding block ---


def test_readme_block_is_replaced_between_its_markers() -> None:
    readme = f"# T\n\nintro\n{report.BLOCK_BEGIN}\nold 12 text\n{report.BLOCK_END}\n\nrest\n"
    out = report.splice_readme(readme, "\nnew {{x}}\n")
    assert out == f"# T\n\nintro\n{report.BLOCK_BEGIN}\nnew {{{{x}}}}\n{report.BLOCK_END}\n\nrest\n"
    assert report.splice_readme(out, "\nnew {{x}}\n") == out  # idempotent


@pytest.mark.parametrize(
    "readme",
    [
        "no markers at all",
        f"{report.BLOCK_BEGIN}\n{report.BLOCK_END}\n{report.BLOCK_BEGIN}\n{report.BLOCK_END}",
        f"{report.BLOCK_BEGIN} only the start",
    ],
)
def test_readme_needs_exactly_one_pair_of_markers(readme: str) -> None:
    with pytest.raises(ReportError, match="exactly one"):
        report.splice_readme(readme, "x")


def test_readme_prose_outside_the_block_may_not_hold_numbers() -> None:
    readme = f"{report.BLOCK_BEGIN}\n{report.BLOCK_END}\nD beat C on 113 worlds\n"
    with pytest.raises(ReportError, match="README outside the generated block"):
        report.splice_readme(readme, "x")


def test_committed_readme_and_its_template_have_no_number_without_a_source() -> None:
    readme = report.README.read_text()
    head, rest = readme.split(report.BLOCK_BEGIN)
    assert bare_numbers(head + rest.split(report.BLOCK_END)[1]) == []
    assert bare_numbers(report.README_TEMPLATE.read_text()) == []
