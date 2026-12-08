"""Expected display text of the Results page, straight from the analysis files.

The numbers-match check (SPEC.md §10 acceptance) compares every element of the built site that
carries a ``data-testid`` with this file: same ids, same text. It is computed here from the
analysis and ledger files themselves, not from ``results.json``, so it checks the whole chain:
bundle, site code and formatting.

Formatting (mirrored, independently written, in ``web/src/lib/format.ts``): values are rounded
half up on their exact binary value (JavaScript's ``toFixed`` rule) at the decimals in
``config/experiments.yaml`` (``replay.results_*``); signed values use "+" or the minus sign
U+2212, and a value that rounds to zero has no sign; counts use thousands separators.

    python -m replay.expected --out web/e2e/generated/expected-results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from replay.bundle import Inputs, display_settings, trigger_labels
from replay.schema import ReplayEpisode
from simulation.config import load_experiments

MINUS = chr(0x2212)  # the minus sign


# --------------------------------------------------------------------------- formatting


def fixed(x: float, d: int) -> str:
    q = Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q:.{d}f}"


def signed(x: float, d: int, prefix: str = "", suffix: str = "") -> str:
    body = fixed(abs(x), d)
    if Decimal(body) == 0:
        return f"{prefix}{body}{suffix}"
    return f"{'+' if x > 0 else MINUS}{prefix}{body}{suffix}"


def interval(lo: str, hi: str) -> str:
    return f"[{lo}, {hi}]"


def count(n: int) -> str:
    return f"{n:,}"


def wtl(w: int, t: int, l: int) -> str:  # noqa: E741
    return f"{w} / {t} / {l}"


def pct(x: float, d: int) -> str:
    return f"{fixed(100 * x, d)}%"


def usd(x: float, d: int) -> str:
    return f"${fixed(x, d)}"


def musd(x: float, d: int) -> str:
    return signed(x / 1e6, d, "$", "M")


def tid(*parts: object) -> str:
    """A data-testid: parts joined by "-", with "+" spelled "plus"."""
    return "-".join(str(p) for p in parts).replace("+", "plus")


SEED_SET_TEXT = {"test": "test seeds", "confirmation": "confirmation seeds"}


def verdict_interval(lo: float, hi: float) -> str:
    if lo <= 0 <= hi:
        return "The 95% interval includes 0: no difference detected."
    return "The 95% interval excludes 0."


# --------------------------------------------------------------------------- page content


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def expected(
    inputs: Inputs,
    display: dict[str, int],
    index: dict[str, Any] | None,
    secondary_model: str,
) -> dict[str, str]:
    dd, nd, pd_ = display["diff_decimals"], display["norm_decimals"], display["p_decimals"]
    ud, cd, sd = display["usd_decimals"], display["pct_decimals"], display["seconds_decimals"]
    prim, conf, sec = _load(inputs.primary), _load(inputs.confirm), _load(inputs.secondary)
    out: dict[str, str] = {}

    def comparison(prefix: str, c: dict[str, Any]) -> None:
        out[tid(prefix, "n")] = count(c["n"])
        out[tid(prefix, "diff")] = signed(c["mean_diff"], dd)
        out[tid(prefix, "ci")] = interval(signed(c["ci_low"], dd), signed(c["ci_high"], dd))
        out[tid(prefix, "wtl")] = wtl(c["wins"], c["ties"], c["losses"])

    # Primary.
    comparison("primary", prim["primary"])
    p = prim["primary"]
    out["primary-verdict"] = verdict_interval(p["ci_low"], p["ci_high"])
    sens = prim["sensitivity_without_timed_out"]
    if sens is not None and sens["n"] == p["n"]:
        out["primary-sens-note"] = (
            "No D episode timed out, so the pre-registered sensitivity analysis equals the primary."
        )
    elif sens is not None:
        comparison("primary-sens", sens)
    for f, row in prim["per_family"].items():
        comparison(tid("primary", f), row["D_vs_C"])
        for v, x in row["normalized_mean"].items():
            out[tid("primary", f, "norm", v)] = fixed(x, nd)

    # Confirmation.
    alpha = conf["config"]["alpha"]
    out["confirm-alpha"] = str(alpha)
    for h in conf["hypotheses"]:
        k = f"h{h['number']}"
        out[tid(k, "label")] = h["hypothesis"]
        out[tid(k, "n")] = count(h["pairs"])
        out[tid(k, "diff")] = signed(h["mean_diff"], dd)
        out[tid(k, "ci")] = interval(signed(h["ci_low"], dd), signed(h["ci_high"], dd))
        out[tid(k, "p")] = fixed(h["p_one_sided"], pd_)
        out[tid(k, "holm")] = fixed(h["holm_adjusted_p"], pd_)
        out[tid(k, "wtl")] = wtl(h["x_wins"], h["ties"], h["x_losses"])
        out[tid(k, "verdict")] = "Supported" if h["supported"] else "Not supported"
    mech = conf["mechanisms"]
    for lv, m in mech["M1"].items():
        out[tid("m1", lv, "diff")] = musd(m["mean_spend_diff_usd"], ud)
        out[tid("m1", lv, "ci")] = interval(musd(m["ci_low_usd"], ud), musd(m["ci_high_usd"], ud))
        out[tid("m1", lv, "verdict")] = "Yes" if m["d_spends_more"] else "No"
    for lv, m in mech["M2"].items():
        for v, x in m["mean_restriction_before_surge"].items():
            out[tid("m2", lv, v)] = fixed(x, nd)
        out[tid("m2", lv, "verdict")] = "Yes" if m["order_aplus_gt_c_gt_d"] else "No"
    for lv, n in conf["d_fallbacks"].items():
        out[tid("confirm", lv, "d-fallbacks")] = count(n)
    for lv, m in mech["M3"].items():
        out[tid("m3", lv, "wins")] = f"C {m['c_wins']} · D {m['d_wins']} · ties {m['ties']}"
        out[tid("m3", lv, "p")] = fixed(m["p_one_sided"], pd_)

    # Mismatch levels (primary method; moderate is the primary analysis itself).
    levels = {"moderate": prim, **{lv: _load(path) for lv, path in inputs.levels.items()}}
    for lv, doc in levels.items():
        comparison(tid("level", lv), doc["primary"])
        out[tid("level", lv, "seeds")] = str(SEED_SET_TEXT.get(doc["seed_set"], doc["seed_set"]))
        for f, row in doc["per_family"].items():
            for v in ("D", "C", "A+"):
                if v in row["normalized_mean"]:
                    out[tid("level", lv, f, "norm", v)] = fixed(row["normalized_mean"][v], nd)

    # Secondary.
    for c in sec["comparisons"]:
        comparison(tid("sec", c["id"]), c["overall"])
        notes = [
            f"{c[side]['arm']} {c[side]['variant']} fell back to the A+ rule on "
            f"{count(fb)} of {count(n)} decisions ({pct(fb / n, cd)})"
            for side, fb, n in (
                ("x", c["x_fallback_decisions"], c["x_decisions"]),
                ("y", c["y_fallback_decisions"], c["y_decisions"]),
            )
            if c[side]["arm"] == secondary_model and fb is not None and n
        ]
        if notes:
            out[tid("sec", c["id"], "caveat")] = "; ".join(notes)

    # Cost and latency (descriptive).
    for r in sec["llm_rates"]:
        k = ("rate", r["arm"], r["variant"], r["family"])
        out[tid(*k, "episodes")] = count(r["episodes"])
        out[tid(*k, "cost")] = usd(r["cost_usd_per_episode"], ud + 2)
        out[tid(*k, "calls")] = fixed(r["calls_per_episode"], sd)
        out[tid(*k, "wall")] = fixed(r["wall_s_per_episode"], sd)
        out[tid(*k, "fallback")] = pct(r["fallback_rate"], cd)
    for path in inputs.ledgers:
        led = _load(path)
        k = ("spend", led["run_id"])
        out[tid(*k, "billed")] = usd(led["spent_usd"] - led["unconfirmed_usd"], ud)
        out[tid(*k, "unconfirmed")] = usd(led["unconfirmed_usd"], ud)

    # Exported worlds (failure examples and the others), chosen by fixed rule.
    if index is None or not index.get("episodes"):
        out["worlds-empty"] = "No episodes exported."
    else:
        for e in index["episodes"]:
            for role in e["roles"]:
                out[tid("world", e["family"], role)] = f"seed {e['seed']}"
    return out


# --------------------------------------------------------------------------- agent console


def latency(x: float | None, d: int) -> str:
    return "\u2014" if x is None else f"{fixed(x, d)} s"


def tool_text(name: str, ok: bool, error_code: str | None, charged: int) -> str:
    text = name if ok else f"{name} (error: {error_code})"
    return f"{text} \u00b7 {count(charged)} rollouts" if charged else text


def expected_console(full: ReplayEpisode, display: dict[str, int], score_d: int) -> dict[str, str]:
    """Agent console text for one B or D episode, from its FULL export (engine-exact replay)."""
    agent = full.agent
    if agent is None:
        raise ValueError("the agent console needs a B or D episode")
    ud, sd = display["usd_decimals"], display["seconds_decimals"]
    out: dict[str, str] = {
        "c-model": agent.model,
        "c-score": fixed(full.meta.raw_score, score_d),
        "c-decisions": count(len(agent.decisions)),
        "c-fallbacks": count(sum(a.source == "fallback" for a in agent.decisions)),
        "c-rollouts": count(sum(a.rollouts_used for a in agent.decisions)),
        "c-cost": usd(sum(m.cost_usd for a in agent.decisions for m in a.model_calls), ud + 2),
    }
    by_day = {dec.day: dec for dec in full.decisions}
    triggers = trigger_labels()
    for a in agent.decisions:
        k = f"c-d{a.day}"
        dec = by_day[a.day]
        out[f"{k}-source"] = "LLM" if a.source == "llm" else "fallback to A+"
        out[f"{k}-plan"] = a.plan_id or "\u2014"
        out[f"{k}-rollouts"] = (
            "not applicable (B does not simulate)"
            if a.rollout_budget == 0
            else f"{count(a.rollouts_used)} of {count(a.rollout_budget)}"
        )
        out[f"{k}-retries"] = count(a.retries)
        out[f"{k}-gate"] = "accepted" if dec.gate_accepted else "rejected"
        out[f"{k}-trigger"] = triggers.get(dec.reason, dec.reason)
        out[f"{k}-rationale"] = a.rationale or "\u2014"
        if a.fallback_reason:
            out[f"{k}-fallback"] = a.fallback_reason
        for j, t in enumerate(a.tool_calls):
            out[f"{k}-t{j}"] = tool_text(t.name, t.ok, t.error_code, t.rollouts_charged)
        for j, m in enumerate(a.model_calls):
            out[f"{k}-m{j}-stage"] = m.stage
            rejected = f"\u2717 rejected: {m.error or 'invalid'}"
            out[f"{k}-m{j}-valid"] = "valid" if m.valid else rejected
            out[f"{k}-m{j}-tokens"] = (
                f"{count(m.input_tokens)} in \u00b7 {count(m.output_tokens)} out \u00b7 "
                f"{count(m.cache_read_tokens)} cached"
            )
            out[f"{k}-m{j}-cost"] = usd(m.cost_usd, ud + 2)
            out[f"{k}-m{j}-latency"] = latency(m.latency_s, sd)
        for c in dec.candidates:
            ck = f"{k}-{c.plan_id}"
            out[f"{ck}-n"] = count(c.n_samples)
            out[f"{ck}-mean"] = fixed(c.mean_score, score_d)
            out[f"{ck}-p10"] = fixed(c.p10_score, score_d)
            out[f"{ck}-p90"] = fixed(c.p90_score, score_d)
            out[f"{ck}-status"] = "chosen" if c.chosen else "not chosen"
    return out


def console_main(full_dir: Path, out: Path) -> int:
    rc = load_experiments().replay
    manifest = _load(full_dir / "index.json")
    result: dict[str, dict[str, str]] = {}
    for e in manifest["episodes"]:
        if e["variant"] not in ("B", "D"):
            continue
        full = ReplayEpisode.model_validate_json((full_dir / e["file"]).read_bytes())
        stem = Path(e["file"]).stem
        result[stem] = expected_console(full, display_settings(), rc.score_decimals)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    n = sum(len(v) for v in result.values())
    print(f"{n} expected console values for {len(result)} episodes written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    analysis = Path("results") / "analysis"
    runs = Path("results") / "experiments"
    ap.add_argument("--primary", type=Path, default=analysis / "primary-v04.json")
    ap.add_argument("--confirm", type=Path, default=analysis / "confirm-v04.json")
    ap.add_argument("--secondary", type=Path, default=analysis / "secondary-v04.json")
    ap.add_argument(
        "--levels",
        nargs="*",
        default=[f"none={analysis / 'levels-none-v04.json'}",
                 f"severe={analysis / 'levels-severe-v04.json'}"],
    )  # fmt: skip
    ap.add_argument(
        "--ledgers",
        type=Path,
        nargs="+",
        default=[runs / "grid-v04" / "ledger.json", runs / "confirm-v04" / "ledger.json"],
    )
    ap.add_argument("--index", type=Path, default=Path("web/public/data/index.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--console-full", type=Path, help="full export dir: also write console text")
    ap.add_argument(
        "--console-out", type=Path, default=Path("web/e2e/generated/expected-console.json")
    )
    args = ap.parse_args(argv)
    if args.console_full:
        console_main(args.console_full, args.console_out)
    levels = dict(spec.split("=", 1) for spec in args.levels)
    inputs = Inputs(
        args.primary,
        args.confirm,
        args.secondary,
        {lv: Path(p) for lv, p in levels.items()},
        list(args.ledgers),
    )
    index = json.loads(args.index.read_text()) if args.index.exists() else None
    exp = load_experiments()
    result = expected(inputs, display_settings(), index, exp.grid.secondary_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{len(result)} expected display values written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
