"""Results bundle for the site's Results page (SPEC.md §10): every number with its source.

The site never computes a result. It reads ``results.json``, built here from the analysis files
in ``results/analysis/`` and the run ledgers. Every value is a leaf ``{"v": value, "src":
"<source>#<JSON pointer>"}`` pointing at the exact field it was copied from, or, for the one
derived kind (billed spend = ledger total - unconfirmed reservations), ``{"v": value, "derived":
"difference", "from": [src_a, src_b]}``. ``sources`` names each file with its sha256, so a
reader (and the tests) can check every number against the file it came from.

    python -m replay.bundle --out web/public/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from simulation.config import load_experiments, load_world

REPO = Path(__file__).resolve().parent.parent
BUNDLE_VERSION = 1

Leaf = dict[str, Any]

COMPARISON = ("n", "mean_diff", "ci_low", "ci_high", "wins", "ties", "losses", "mean_raw_diff")
HYPOTHESIS = (
    "hypothesis",
    "number",
    "level",
    "family",
    "x",
    "y",
    "direction",
    "pairs",
    "mean_diff",
    "ci_low",
    "ci_high",
    "p_one_sided",
    "holm_adjusted_p",
    "supported",
    "x_wins",
    "ties",
    "x_losses",
)
RATES = (
    "arm",
    "variant",
    "family",
    "episodes",
    "fallback_rate",
    "timed_out_episodes",
    "calls_per_episode",
    "tokens_per_episode",
    "wall_s_per_episode",
    "cost_usd_per_episode",
    "rollouts_per_episode",
)


def pointer(path: Iterable[str | int]) -> str:
    """RFC 6901 JSON pointer."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in path)


def resolve(doc: Any, ptr: str) -> Any:
    """The value at a JSON pointer (RFC 6901); KeyError/IndexError if it is not there."""
    cur: Any = doc
    for raw in ptr.split("/")[1:]:
        part = raw.replace("~1", "/").replace("~0", "~")
        cur = cast(Any, cur[int(part)] if isinstance(cur, list) else cur[part])
    return cur


@dataclass(frozen=True)
class Source:
    name: str
    path: Path
    doc: Any

    def leaf(self, *path: str | int) -> Leaf:
        ptr = pointer(path)
        value = resolve(self.doc, ptr)
        if isinstance(value, (dict, list)):
            raise TypeError(f"{self.name}#{ptr} is not a single value")
        return {"v": value, "src": f"{self.name}#{ptr}"}

    def leaves(self, path: tuple[str | int, ...], keys: Iterable[str]) -> dict[str, Leaf]:
        return {k: self.leaf(*path, k) for k in keys}


def load_source(name: str, path: Path) -> Source:
    return Source(name, path, json.loads(path.read_text()))


def _comparison(src: Source, path: tuple[str | int, ...]) -> dict[str, Leaf]:
    return src.leaves(path, COMPARISON)


def _primary(p: Source) -> dict[str, Any]:
    d = p.doc
    families: dict[str, Any] = {}
    for f, row in d["per_family"].items():
        base = ("per_family", f)
        families[f] = {
            "pairs": p.leaf(*base, "pairs"),
            "timed_out": p.leaf(*base, "timed_out"),
            "D_vs_C": _comparison(p, (*base, "D_vs_C")),
            "normalized_mean": p.leaves((*base, "normalized_mean"), row["normalized_mean"]),
            "raw_mean": p.leaves((*base, "raw_mean"), row["raw_mean"]),
        }
    sens = d["sensitivity_without_timed_out"]
    return {
        "seed_set": p.leaf("seed_set"),
        "arm": p.leaf("arm"),
        "mismatch": p.leaf("mismatch"),
        "rollout_budget": p.leaf("rollout_budget"),
        "d_decision_config_hash": p.leaf("d_decision_config_hash"),
        "overall": _comparison(p, ("primary",)),
        "sensitivity_without_timed_out": None
        if sens is None
        else _comparison(p, ("sensitivity_without_timed_out",)),
        "per_family": families,
        "a_reference": p.leaves(("a_reference", "mean_raw_by_family"), d["per_family"]),
        "code_versions": [
            p.leaves(("input_code_versions", i), ("git_commit", "lines", "dirty_lines"))
            for i in range(len(d["input_code_versions"]))
        ],
    }


def _confirm(c: Source) -> dict[str, Any]:
    d = c.doc
    mech = d["mechanisms"]
    levels = list(mech["M1"])
    return {
        "seed_set": c.leaf("seed_set"),
        "arm": c.leaf("arm"),
        "alpha": c.leaf("config", "alpha"),
        "hypotheses": [
            c.leaves(("hypotheses", i), HYPOTHESIS) for i in range(len(d["hypotheses"]))
        ],
        "M1": {
            lv: c.leaves(
                ("mechanisms", "M1", lv),
                ("pairs", "mean_spend_diff_usd", "ci_low_usd", "ci_high_usd", "d_spends_more"),
            )
            for lv in levels
        },
        "M2": {
            lv: {
                "mean_restriction_before_surge": c.leaves(
                    ("mechanisms", "M2", lv, "mean_restriction_before_surge"),
                    mech["M2"][lv]["mean_restriction_before_surge"],
                ),
                "order_aplus_gt_c_gt_d": c.leaf("mechanisms", "M2", lv, "order_aplus_gt_c_gt_d"),
            }
            for lv in levels
        },
        "M3": {
            lv: c.leaves(
                ("mechanisms", "M3", lv), ("pairs", "c_wins", "d_wins", "ties", "p_one_sided")
            )
            for lv in levels
        },
        "d_fallback_decisions": c.leaves(("d_fallbacks",), d["d_fallbacks"]),
        "code_versions": [
            c.leaves(("input_code_versions", i), ("git_commit", "lines", "dirty_lines"))
            for i in range(len(d["input_code_versions"]))
        ],
    }


def _secondary(s: Source) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for i, comp in enumerate(s.doc["comparisons"]):
        base = ("comparisons", i)
        out.append(
            {
                "id": s.leaf(*base, "id"),
                "question": s.leaf(*base, "question"),
                "x": s.leaves((*base, "x"), ("variant", "arm")),
                "y": s.leaves((*base, "y"), ("variant", "arm")),
                "x_fallback_decisions": s.leaf(*base, "x_fallback_decisions"),
                "x_decisions": s.leaf(*base, "x_decisions"),
                **{
                    k: None if comp[k] is None else s.leaf(*base, k)
                    for k in ("y_fallback_decisions", "y_decisions")
                },
                "overall": _comparison(s, (*base, "overall")),
                "per_family": {
                    f: {
                        **_comparison(s, (*base, "per_family", f)),
                        "normalized_mean": s.leaves(
                            (*base, "per_family", f, "normalized_mean"), ("x", "y")
                        ),
                    }
                    for f in comp["per_family"]
                },
            }
        )
    rates = s.doc["llm_rates"]
    return {
        "label": s.leaf("label"),
        "comparisons": out,
        # Every LLM variant run on the test seeds (the primary file predates runs B and Haiku).
        "llm_rates": [s.leaves(("llm_rates", i), RATES) for i in range(len(rates))],
    }


def _ledger(src: Source) -> dict[str, Any]:
    spent, unconfirmed = src.leaf("spent_usd"), src.leaf("unconfirmed_usd")
    return {
        "run_id": src.leaf("run_id"),
        "ledger_total_usd": spent,
        "unconfirmed_usd": unconfirmed,
        "billed_usd": {
            "v": spent["v"] - unconfirmed["v"],
            "derived": "difference",
            "from": [spent["src"], unconfirmed["src"]],
        },
    }


def _level(src: Source) -> dict[str, Any]:
    """D vs C at another mismatch level, by the primary method (descriptive)."""
    d = src.doc
    return {
        "seed_set": src.leaf("seed_set"),
        "mismatch": src.leaf("mismatch"),
        "overall": _comparison(src, ("primary",)),
        "per_family": {
            f: {
                "D_vs_C": _comparison(src, ("per_family", f, "D_vs_C")),
                "normalized_mean": src.leaves(
                    ("per_family", f, "normalized_mean"), row["normalized_mean"]
                ),
            }
            for f, row in d["per_family"].items()
        },
    }


@dataclass(frozen=True)
class Inputs:
    primary: Path
    confirm: Path
    secondary: Path
    levels: dict[str, Path]  # mismatch level -> experiments.analysis output on another level
    ledgers: list[Path]
    fixture: bool = False  # synthetic data for CI; the site labels it "not results"


def build(inputs: Inputs, display: dict[str, int]) -> dict[str, Any]:
    srcs = {
        "primary": load_source("primary", inputs.primary),
        "confirm": load_source("confirm", inputs.confirm),
        "secondary": load_source("secondary", inputs.secondary),
        **{f"level:{lv}": load_source(f"level:{lv}", p) for lv, p in inputs.levels.items()},
    }
    ledgers = [load_source(f"ledger:{i}", p) for i, p in enumerate(inputs.ledgers)]
    srcs.update({s.name: s for s in ledgers})
    return {
        "bundle_version": BUNDLE_VERSION,
        "fixture": inputs.fixture,
        "display": display,
        "triggers": trigger_labels(),
        "notes": {
            "sign": "diff = first - second on A-normalized scores; negative = first better",
            "primary": "pre-registered primary comparison (SPEC §9.1)",
            "confirm": "pre-registered confirmatory tests, Holm-corrected (SPEC §9.1b)",
            "secondary": "secondary, descriptive; no multiplicity correction",
            "levels": "primary method at other mismatch levels: secondary, descriptive",
            "billed_usd": "ledger total minus unconfirmed spend (calls whose bill was never "
            "confirmed; almost certainly not billed)",
        },
        "sources": {
            n: {"path": _rel(s.path), "sha256": hashlib.sha256(s.path.read_bytes()).hexdigest()}
            for n, s in srcs.items()
        },
        "primary": _primary(srcs["primary"]),
        "confirm": _confirm(srcs["confirm"]),
        "secondary": _secondary(srcs["secondary"]),
        "levels": {lv: _level(srcs[f"level:{lv}"]) for lv in inputs.levels},
        "spend": [_ledger(s) for s in ledgers],
    }


def _rel(path: Path) -> str:
    p = path.resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def iter_leaves(node: Any) -> Iterable[Leaf]:
    """Every leaf in a bundle (sourced or derived)."""
    if isinstance(node, dict):
        if "v" in node and ("src" in node or "derived" in node):
            yield node  # pyright: ignore[reportReturnType]
            return
        for v in node.values():  # pyright: ignore[reportUnknownVariableType]
            yield from iter_leaves(v)
    elif isinstance(node, list):
        for v in node:  # pyright: ignore[reportUnknownVariableType]
            yield from iter_leaves(v)


def verify(bundle: dict[str, Any], read: Callable[[str], bytes]) -> int:
    """Check each source file is unchanged (sha256) and every leaf equals the field it points
    at (``read(path) -> bytes``); returns the number of leaves checked."""
    docs: dict[str, Any] = {}
    for name, meta in bundle["sources"].items():
        raw = read(meta["path"])
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"source {name} ({meta['path']}) changed since the bundle was built")
        docs[name] = json.loads(raw)
    n = 0
    for leaf in iter_leaves(bundle):
        srcs = [leaf["src"]] if "src" in leaf else list(leaf["from"])
        vals = [resolve(docs[s.split("#", 1)[0]], s.split("#", 1)[1]) for s in srcs]
        want = vals[0] if "src" in leaf else vals[0] - vals[1]
        if leaf["v"] != want:
            raise ValueError(f"{srcs}: bundle has {leaf['v']!r}, source has {want!r}")
        n += 1
    return n


def trigger_labels() -> dict[str, str]:
    """Readable text for each replan trigger code (simulation/replan.py), from world config."""
    w = load_world()
    return {
        "start": "Start of the episode",
        "cadence": f"Scheduled review (every {w.replan_every_days} days)",
        "low_storage": f"Storage fell below {round(100 * w.replan_storage_frac)}% of capacity",
        "pipe_failure": "A pipe failure was observed the previous day",
    }


def display_settings() -> dict[str, int]:
    rc = load_experiments().replay
    return {
        "diff_decimals": rc.results_diff_decimals,
        "norm_decimals": rc.results_norm_decimals,
        "p_decimals": rc.results_p_decimals,
        "usd_decimals": rc.results_usd_decimals,
        "pct_decimals": rc.results_pct_decimals,
        "seconds_decimals": rc.results_seconds_decimals,
        "score_decimals": rc.score_decimals,
        "ml_decimals": rc.world_ml_decimals,
        "world_usd_decimals": rc.world_usd_decimals,
        "satisfaction_decimals": rc.world_satisfaction_decimals,
        "world_pct_decimals": rc.world_pct_decimals,
        "factor_decimals": rc.world_factor_decimals,
        "fan_plans": rc.timeline_fan_plans,
        "race_ms_per_day": rc.race_ms_per_day,
    }


ANALYSIS_DIR = REPO / "results" / "analysis"
RUNS_DIR = REPO / "results" / "experiments"


def default_inputs() -> Inputs:
    """The v0.4 result files the site and the report are built from."""
    return Inputs(
        ANALYSIS_DIR / "primary-v04.json",
        ANALYSIS_DIR / "confirm-v04.json",
        ANALYSIS_DIR / "secondary-v04.json",
        {lv: ANALYSIS_DIR / f"levels-{lv}-v04.json" for lv in ("none", "severe")},
        [RUNS_DIR / "grid-v04" / "ledger.json", RUNS_DIR / "confirm-v04" / "ledger.json"],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    d = default_inputs()
    ap.add_argument("--primary", type=Path, default=d.primary)
    ap.add_argument("--confirm", type=Path, default=d.confirm)
    ap.add_argument("--secondary", type=Path, default=d.secondary)
    ap.add_argument(
        "--levels",
        nargs="*",
        default=[f"{lv}={path}" for lv, path in d.levels.items()],
        help="LEVEL=path of experiments.analysis output at that mismatch level",
    )
    ap.add_argument("--ledgers", type=Path, nargs="+", default=d.ledgers)
    ap.add_argument("--fixture", action="store_true", help="synthetic CI data (labelled)")
    ap.add_argument("--out", type=Path, required=True, help="directory for results.json")
    args = ap.parse_args(argv)
    levels = dict(spec.split("=", 1) for spec in args.levels)
    inputs = Inputs(
        args.primary,
        args.confirm,
        args.secondary,
        {lv: Path(p) for lv, p in levels.items()},
        list(args.ledgers),
        args.fixture,
    )
    bundle = build(inputs, display_settings())
    n = verify(bundle, lambda p: (REPO / p).read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    body = json.dumps(bundle, separators=(",", ":"))
    (args.out / "results.json").write_text(body)
    print(f"results.json: {n} numbers, each checked against its source ({len(body) / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
