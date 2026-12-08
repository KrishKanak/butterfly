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
from collections.abc import Callable, Iterable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, cast

from replay.bundle import Inputs, display_settings, trigger_labels
from replay.schema import ActualDay, Band, ReplayEpisode, WebCandidate
from replay.web import slim_candidate
from simulation.config import ReplayConfig, load_experiments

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


TIMES = chr(0x00D7)  # multiplication sign


def grouped(x: float, d: int) -> str:
    """Fixed decimals with thousands separators, e.g. 12,000.0 (mirrors format.ts)."""
    q = Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q:,.{d}f}"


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
        "c-cost": usd(seqsum(m.cost_usd for a in agent.decisions for m in a.model_calls), ud + 2),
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


# --------------------------------------------------------------------------- world page


def seqsum(xs: Iterable[float]) -> float:
    """Left-to-right float sum, like JavaScript's reduce. Python's sum() compensates rounding
    (3.12+), so it can differ from the page in the last bit."""
    total = 0.0
    for x in xs:
        total += x
    return total


def nice(name: str) -> str:
    return name.replace("_", " ")


def day_totals(d: ActualDay) -> dict[str, float]:
    """Per-day totals over districts; the page sums in the same order (format.ts)."""
    return {
        "demand": seqsum(d.demand_essential_ml) + seqsum(d.demand_discretionary_ml),
        "served": seqsum(d.served_essential_ml) + seqsum(d.served_discretionary_ml),
    }


def expected_world(full: ReplayEpisode, display: dict[str, int]) -> dict[str, str]:
    """World page text for one episode, from its FULL export. Actual history and hidden
    truth only; nothing hypothetical."""
    md, ud = display["ml_decimals"], display["world_usd_decimals"]
    sd, pd = display["satisfaction_decimals"], display["world_pct_decimals"]
    fd = display["factor_decimals"]
    m, days = full.meta, full.actual.days

    def ml(x: float) -> str:
        return f"{grouped(x, md)} ML"

    def money(x: float) -> str:
        return f"${grouped(x, ud)}"

    out: dict[str, str] = {
        "w-score": fixed(m.raw_score, display["score_decimals"]),
        "w-capacity": ml(m.capacity_ml),
        "w-final-storage": ml(days[-1].storage_ml),
        "w-final-budget": money(days[-1].budget_usd),
        "w-spend": money(days[-1].spend_usd),
        # The scored totals (unrounded), not sums of the rounded daily values.
        "w-unmet-essential": ml(m.terms["unmet_essential_ml"]),
        "w-curtailed": ml(m.terms["curtailed_discretionary_ml"]),
        "w-imports": ml(seqsum(d.import_received_ml for d in days)),
        "w-max-restriction": count(max(d.restriction for d in days)),
    }
    for i, dist in enumerate(m.district_ids):
        k = f"w-dist-{dist}"
        out[f"{k}-demand-ess"] = ml(seqsum(d.demand_essential_ml[i] for d in days))
        out[f"{k}-served-ess"] = ml(seqsum(d.served_essential_ml[i] for d in days))
        out[f"{k}-demand-disc"] = ml(seqsum(d.demand_discretionary_ml[i] for d in days))
        out[f"{k}-served-disc"] = ml(seqsum(d.served_discretionary_ml[i] for d in days))
    for i, a in enumerate(full.actual.alerts):
        out[f"w-alert-{i}-day"] = f"day {a.day}"
        out[f"w-alert-{i}-msg"] = a.message
    if not full.actual.alerts:
        out["w-alerts-none"] = "No alerts in this episode."
    triggers = trigger_labels()
    decision_reasons = {dec.day: dec.reason for dec in full.decisions}
    for d in days:
        k = f"w-day-{d.day}"
        t = day_totals(d)
        out[f"{k}-storage"] = grouped(d.storage_ml, md)
        out[f"{k}-observed"] = grouped(d.observed_storage_ml, md)
        out[f"{k}-inflow"] = grouped(d.inflow_ml, md)
        out[f"{k}-demand"] = grouped(t["demand"], md)
        out[f"{k}-served"] = grouped(t["served"], md)
        out[f"{k}-unmet"] = grouped(d.unmet_essential_ml, md)
        out[f"{k}-import"] = grouped(d.import_received_ml, md)
        out[f"{k}-restriction"] = count(d.restriction)
        out[f"{k}-satisfaction"] = fixed(d.satisfaction, sd)
        out[f"{k}-budget"] = money(d.budget_usd)
        out[f"{k}-spend"] = money(d.spend_usd)
        if d.day in decision_reasons:
            out[f"{k}-decision"] = triggers.get(decision_reasons[d.day], decision_reasons[d.day])
    h = full.hidden_truth
    mm = h.mismatch

    def num(src: dict[str, object], key: str) -> float:
        v = src[key]
        assert isinstance(v, (int, float))
        return float(v)

    def ival(src: dict[str, object], key: str) -> int:
        v = src[key]
        assert isinstance(v, int)
        return v

    delays = mm["repair_delay_days"]
    assert isinstance(delays, list)
    out["w-h-level"] = str(mm["level"])
    out["w-h-leakage"] = signed(100 * num(mm, "leakage_error"), pd, suffix="%")
    out["w-h-elasticity"] = signed(100 * num(mm, "elasticity_error"), pd, suffix="%")
    out["w-h-forecast-bias"] = signed(100 * num(mm, "forecast_bias"), pd, suffix="%")
    out["w-h-repair-delays"] = ", ".join(
        f"{nice(r)} +{n} d" for r, n in zip(m.repair_ids, cast(list[int], delays), strict=True)
    )
    f, sg = h.failure, h.surge
    out["w-h-failure"] = (
        "none"
        if f is None
        else f"day {ival(f, 'day')}; leakage +{fixed(100 * num(f, 'leakage_increase'), pd)} "
        f"points; main capacity {TIMES} {fixed(num(f, 'q_max_factor'), fd)}"
    )
    out["w-h-surge"] = (
        "none"
        if sg is None
        else f"days {ival(sg, 'start_day')}\u2013"
        f"{ival(sg, 'start_day') + ival(sg, 'duration_days') - 1}; "
        f"demand {TIMES} {fixed(num(sg, 'multiplier'), fd)}"
    )
    return out


# --------------------------------------------------------------------------- timeline explorer


def js_str(v: object) -> str:
    """String(v) as JavaScript writes it (action arguments on the page)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    if isinstance(v, (int, str)):
        return str(v)
    return json.dumps(v, separators=(",", ":"))


def action_text(a: dict[str, object]) -> str:
    """Mirror of format.ts actionText: "kind key=value ..."."""
    args = [f"{k}={js_str(v)}" for k, v in a.items() if k != "kind"]
    return " ".join([str(a["kind"]), *args])


def fan_plans(cands: Sequence[WebCandidate], k: int) -> list[WebCandidate]:
    """The plans drawn as fans: best ``k`` by mean score (ties by plan id), always including
    the chosen plan (it replaces the last one). Mirrored in Timeline.tsx."""
    ranked = sorted(cands, key=lambda c: (c.mean_score, c.plan_id))
    top = ranked[:k]
    chosen = next((c for c in cands if c.chosen), None)
    if chosen is not None and chosen not in top:
        top = [*top[: k - 1], chosen]
    return top


def band_text(b: Band, i: int, fmt: Callable[[float], str]) -> str:
    """p10 / median / p90 on one day."""
    return f"{fmt(b.lo[i])} / {fmt(b.mid[i])} / {fmt(b.hi[i])}"


def readout_days(first: int, last: int) -> list[int]:
    """Days the e2e check reads the fan values at: decision day, middle, last."""
    return sorted({first, (first + last) // 2, last})


def expected_timeline(
    full: ReplayEpisode, display: dict[str, int], rc: ReplayConfig
) -> dict[str, object]:
    """Timeline explorer text for one C or D episode. Fan values are the site's slim bands,
    computed by replay/web.py from this FULL export (that step is checked against the full
    samples in tests/unit/test_replay_web.py); everything else comes straight from the export."""
    md, ud, sd = display["ml_decimals"], display["world_usd_decimals"], display["score_decimals"]
    triggers = trigger_labels()
    days = full.actual.days
    tree: dict[str, str] = {}
    decisions: dict[str, object] = {}

    def ml(x: float) -> str:
        return grouped(x, md)

    def money(x: float) -> str:
        return f"${grouped(x, ud)}"

    for dec in full.decisions:
        k = f"t-node-{dec.day}"
        tree[k] = f"day {dec.day}"
        tree[f"{k}-plans"] = f"{count(len(dec.candidates))} plans"
        tree[f"{k}-chosen"] = dec.chosen_plan_id or "\u2014"
        panel: dict[str, str] = {
            "t-dec-title": f"Decision on day {dec.day}: {triggers.get(dec.reason, dec.reason)}",
            "t-dec-actions": "; ".join(
                f"{action_text(a)} ({o})" for a, o in zip(dec.actions, dec.outcomes, strict=True)
            )
            or "none",
            "t-dec-gate": "accepted" if dec.gate_accepted else "rejected",
            "t-dec-rollouts": count(dec.rollouts_used),
        }
        readouts: dict[str, dict[str, str]] = {}
        if not dec.candidates:
            panel["t-dec-empty"] = "No plans were simulated at this decision."
        else:
            slim = [slim_candidate(c, rc) for c in dec.candidates]
            for c in sorted(slim, key=lambda c: (c.mean_score, c.plan_id)):
                ck = f"t-c-{c.plan_id}"
                panel[f"{ck}-n"] = count(c.n_samples)
                panel[f"{ck}-mean"] = fixed(c.mean_score, sd)
                panel[f"{ck}-p10"] = fixed(c.p10_score, sd)
                panel[f"{ck}-p90"] = fixed(c.p90_score, sd)
                panel[f"{ck}-status"] = "chosen" if c.chosen else "not chosen"
            shown = fan_plans(slim, rc.timeline_fan_plans)
            first = dec.day
            last = days[-1].day
            spent_before = days[first - 1].spend_usd if first > 0 else 0.0
            for rd in readout_days(first, last):
                i = rd - first
                r: dict[str, str] = {"t-r-day": f"day {rd}"}
                for c in shown:
                    rk = f"t-r-{c.plan_id}"
                    if c.bands is not None:
                        b = c.bands
                        r[f"{rk}-storage"] = band_text(b.storage_ml, i, ml)
                        r[f"{rk}-unmet"] = band_text(b.unmet_essential_ml, i, ml)
                        r[f"{rk}-spend"] = band_text(b.spend_usd, i, money)
                    else:
                        ex = c.examples
                        r[f"{rk}-storage"] = "; ".join(ml(x.storage_ml[i]) for x in ex)
                        r[f"{rk}-unmet"] = "; ".join(ml(x.unmet_essential_ml[i]) for x in ex)
                        r[f"{rk}-spend"] = "; ".join(money(x.spend_usd[i]) for x in ex)
                a = days[rd]
                r["t-r-actual-storage"] = ml(a.storage_ml)
                r["t-r-actual-unmet"] = ml(a.unmet_essential_ml)
                r["t-r-actual-spend"] = money(a.spend_usd - spent_before)
                readouts[str(rd)] = r
        decisions[str(dec.day)] = {"panel": panel, "readouts": readouts}
    return {"tree": tree, "decisions": decisions}


# --------------------------------------------------------------------------- city view / race


RACE_VARIANTS = ("A+", "C", "D")


def vkey(variant: str) -> str:
    return variant.replace("+", "plus")


def expected_city(full: ReplayEpisode, display: dict[str, int]) -> dict[str, dict[str, str]]:
    """City-panel text for one episode, per day (key = day), from its FULL export. Running
    totals sum the exported daily values left to right, like the page."""
    md, ud, pd = (
        display["ml_decimals"],
        display["world_usd_decimals"],
        display["world_pct_decimals"],
    )
    m, days = full.meta, full.actual.days
    v = vkey(m.variant)
    out: dict[str, dict[str, str]] = {}
    unmet_cum = 0.0
    failed_on: int | None = None
    for d in days:
        unmet_cum += d.unmet_essential_ml
        if d.failure_event and failed_on is None:
            failed_on = d.day
        k = f"r-{v}"
        t: dict[str, str] = {
            f"{k}-score": fixed(m.raw_score, display["score_decimals"]),
            f"{k}-storage": f"{grouped(d.storage_ml, md)} ML",
            f"{k}-storage-pct": f"{fixed(100 * d.storage_ml / m.capacity_ml, pd)}%",
            f"{k}-inflow": f"{grouped(d.inflow_ml, md)} ML",
            f"{k}-restriction": f"level {d.restriction}",
            f"{k}-import": f"{grouped(d.import_received_ml, md)} ML",
            f"{k}-unmet-cum": f"{grouped(unmet_cum, md)} ML",
            f"{k}-spend": f"${grouped(d.spend_usd, ud)}",
            f"{k}-budget": f"${grouped(d.budget_usd, ud)}",
            f"{k}-failure": "none yet" if failed_on is None else f"since day {failed_on}",
        }
        for i, dist in enumerate(m.district_ids):
            dem = d.demand_essential_ml[i] + d.demand_discretionary_ml[i]
            srv = d.served_essential_ml[i] + d.served_discretionary_ml[i]
            t[f"{k}-dist-{dist}"] = "\u2014" if dem <= 0 else f"{fixed(100 * srv / dem, pd)}%"
        out[str(d.day)] = t
    return out


def console_main(full_dir: Path, out: Path) -> int:
    rc = load_experiments().replay
    manifest = _load(full_dir / "index.json")
    result: dict[str, dict[str, str]] = {}
    world: dict[str, dict[str, str]] = {}
    timeline: dict[str, object] = {}
    for e in manifest["episodes"]:
        full = ReplayEpisode.model_validate_json((full_dir / e["file"]).read_bytes())
        stem = Path(e["file"]).stem
        world[stem] = expected_world(full, display_settings())
        if e["variant"] in ("B", "D"):
            result[stem] = expected_console(full, display_settings(), rc.score_decimals)
        if e["variant"] in ("C", "D"):
            timeline[stem] = expected_timeline(full, display_settings(), rc)
    out.parent.mkdir(parents=True, exist_ok=True)  # absent on a fresh checkout (git-ignored)
    out.with_name("expected-timeline.json").write_text(
        json.dumps(timeline, indent=1, ensure_ascii=False)
    )
    print(f"expected timeline text for {len(timeline)} episodes")
    city: dict[str, dict[str, dict[str, str]]] = {}
    for e in manifest["episodes"]:
        full = ReplayEpisode.model_validate_json((full_dir / e["file"]).read_bytes())
        city[Path(e["file"]).stem] = expected_city(full, display_settings())
    out.with_name("expected-city.json").write_text(json.dumps(city, ensure_ascii=False))
    print(f"expected city text for {len(city)} episodes")
    world_out = out.with_name("expected-world.json")
    world_out.write_text(json.dumps(world, indent=1, ensure_ascii=False))
    print(
        f"{sum(len(v) for v in world.values())} expected world values for {len(world)} "
        f"episodes written to {world_out}"
    )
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
