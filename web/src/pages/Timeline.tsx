import { useEffect, useState } from "react";
import { FanChart, type FanData } from "../components/FanChart";
import type { ActualDay, Display, EpisodeIndex, IndexEntry, WebCandidate, WebDecision, WebEpisode } from "../lib/data";
import { loadEpisode } from "../lib/data";
import { DASH, actionText, count, familyName, fixed, grouped } from "../lib/format";

const ROLE_TEXT: Record<string, string> = {
  median: "median D − C in its family (raw score)",
  largest_loss: "D's largest loss to C, the failure example",
  largest_win: "D's largest win over C",
};

type Metric = "storage" | "unmet" | "spend";
const METRICS: { key: Metric; label: string; unit: string }[] = [
  { key: "storage", label: "Reservoir storage", unit: "ML, end of day" },
  { key: "unmet", label: "Essential demand unmet", unit: "ML per day" },
  { key: "spend", label: "Money spent since the decision", unit: "$" },
];

function stem(file: string): string {
  return file.replace(/^episodes\//, "").replace(/\.json$/, "");
}

/** Best ``k`` by mean score (ties by plan id), always including the chosen plan. Mirrors replay/expected.py fan_plans. */
function fanPlans(cands: WebCandidate[], k: number): WebCandidate[] {
  const ranked = [...cands].sort((a, b) => a.mean_score - b.mean_score || (a.plan_id < b.plan_id ? -1 : a.plan_id > b.plan_id ? 1 : 0));
  let top = ranked.slice(0, k);
  const chosen = cands.find((c) => c.chosen);
  if (chosen && !top.includes(chosen)) top = [...top.slice(0, k - 1), chosen];
  return top;
}

function byScore(cands: WebCandidate[]): WebCandidate[] {
  return [...cands].sort((a, b) => a.mean_score - b.mean_score || (a.plan_id < b.plan_id ? -1 : a.plan_id > b.plan_id ? 1 : 0));
}

export interface TimelineRoute { episode: string | null; decision: number | null; day: number | null; metric: Metric }

export function parseTimelineArg(arg: string | null): TimelineRoute {
  const [episode, decision, day, metric] = (arg ?? "").split("/");
  const num = (s: string | undefined) => (s !== undefined && /^\d+$/.test(s) ? Number(s) : null);
  const m: Metric = metric === "unmet" || metric === "spend" ? metric : "storage";
  return { episode: episode ? decodeURIComponent(episode) : null, decision: num(decision), day: num(day), metric: m };
}

/** The view is in the URL (#timeline/<episode>/<decision day>/<day>/<measure>) so it can be linked. */
function go(episode: string, decision: number, day: number, metric: Metric = "storage"): void {
  const m = metric === "storage" ? "" : `/${metric}`;
  window.location.hash = `#timeline/${episode}/${String(decision)}/${String(day)}${m}`;
}

/** Timeline explorer (SPEC §10): the decisions as a branching tree, and each decision's candidate futures against what actually happened. */
export function Timeline({ index, display, triggers, route }: { index: EpisodeIndex | null; display: Display; triggers: Record<string, string>; route: TimelineRoute }) {
  const episodes = (index?.episodes ?? []).filter((e) => e.variant === "C" || e.variant === "D");
  const notFound = route.episode !== null && !episodes.some((e) => stem(e.file) === route.episode);
  const current: IndexEntry | null = notFound
    ? null
    : (episodes.find((e) => stem(e.file) === route.episode) ?? episodes.find((e) => e.variant === "D") ?? null);
  const [state, setState] = useState<{ file: string; ep: WebEpisode } | { file: string; error: string } | null>(null);

  useEffect(() => {
    if (!current) return;
    let live = true;
    loadEpisode(current.file)
      .then((ep) => { if (live) setState({ file: current.file, ep }); })
      .catch((e: unknown) => { if (live) setState({ file: current.file, error: String(e) }); });
    return () => { live = false; };
  }, [current]);

  if (episodes.length === 0) {
    return <main><h1>Timeline explorer</h1><p data-testid="timeline-empty">No C or D episodes exported.</p></main>;
  }
  const worlds = [...new Map(episodes.map((e) => [`${e.family}-${String(e.seed)}`, e])).values()];
  return (
    <main className="timeline">
      <header className="page-head">
        <h1>Timeline explorer</h1>
        <p className="lede">
          Each decision as a branch point: the candidate plans the controller simulated (hypothetical futures, on its own
          model of the world) next to what actually happened. Blue (dashed, or a shaded band) is
          hypothetical; the solid line in the text colour is the actual history.
        </p>
        <label className="picker">
          Episode{" "}
          <select
            aria-label="Episode"
            value={current ? stem(current.file) : ""}
            onChange={(ev) => { window.location.hash = `#timeline/${ev.target.value}`; }}
          >
            {worlds.map((w) => (
              <optgroup key={`${w.family}-${String(w.seed)}`} label={`${familyName(w.family)}, seed ${String(w.seed)}: ${w.roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}`}>
                {episodes.filter((e) => e.family === w.family && e.seed === w.seed).map((e) => (
                  <option key={e.file} value={stem(e.file)}>
                    {`${familyName(e.family)} ${String(e.seed)}: ${e.variant === "D" ? "D (LLM + simulation)" : "C (search over simulated futures)"}`}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </header>
      {notFound ? (
        <p className="status-line error" role="alert" data-testid="timeline-not-found">
          No exported C or D episode is named “{route.episode}”. Pick one from the list above.
        </p>
      ) : current === null ? null : state === null || state.file !== current.file ? (
        <p className="status-line">Loading episode…</p>
      ) : "error" in state ? (
        <p className="status-line error" role="alert">Could not load the episode: {state.error}</p>
      ) : (
        <EpisodeTimeline ep={state.ep} name={stem(current.file)} display={display} triggers={triggers} route={route} />
      )}
    </main>
  );
}

function EpisodeTimeline({ ep, name, display, triggers, route }: { ep: WebEpisode; name: string; display: Display; triggers: Record<string, string>; route: TimelineRoute }) {
  const metric = route.metric;
  const decisions = ep.decisions;
  const days = ep.actual.days;
  const lastDay = days.length - 1;
  const dec = decisions.find((d) => d.day === route.decision) ?? decisions[0];
  if (!dec) return <p>This episode has no decisions.</p>;
  const readDay = route.day !== null && route.day >= dec.day && route.day <= lastDay ? route.day : dec.day;
  return (
    <>
      <Tree decisions={decisions} selected={dec.day} lastDay={lastDay} triggers={triggers} onPick={(d) => { go(name, d, d, metric); }} />
      <DecisionPanel
        dec={dec}
        days={days}
        name={name}
        display={display}
        triggers={triggers}
        metric={metric}
        readDay={readDay}
        isD={ep.meta.variant === "D"}
      />
    </>
  );
}

/** The branching tree: the actual history as a trunk, each decision a node with one stub per simulated plan. */
function Tree({ decisions, selected, lastDay, triggers, onPick }: { decisions: WebDecision[]; selected: number; lastDay: number; triggers: Record<string, string>; onPick: (day: number) => void }) {
  const W = 900;
  const H = 96;
  const L = 16;
  const R = 34;
  const trunk = 64;
  const x = (d: number) => L + (d / Math.max(lastDay, 1)) * (W - L - R);
  const MAX_STUBS = 12;
  return (
    <section className="tree" aria-label="Decisions">
      <h2>Decisions</h2>
      <svg viewBox={`0 0 ${String(W)} ${String(H)}`} className="tree-svg" aria-hidden="true">
        <line className="trunk" x1={x(0)} x2={x(lastDay)} y1={trunk} y2={trunk} />
        <text className="tree-label" x={x(0)} y={H - 4}>day 0</text>
        <text className="tree-label" x={x(lastDay)} y={H - 4} textAnchor="end">day {lastDay}</text>
        {decisions.map((d) => {
          const n = Math.min(d.candidates.length, MAX_STUBS);
          const chosenIdx = Math.max(0, byScore(d.candidates).findIndex((c) => c.chosen));
          return (
            <g key={d.day} className={d.day === selected ? "node node-selected" : "node"} onClick={() => { onPick(d.day); }}>
              {Array.from({ length: n }, (_, i) => {
                const spread = n > 1 ? (i / (n - 1) - 0.5) * 2 : 0;
                const isChosen = i === Math.min(chosenIdx, n - 1) && d.candidates.some((c) => c.chosen);
                return <line key={i} className={isChosen ? "stub stub-chosen" : "stub"} x1={x(d.day)} y1={trunk} x2={x(d.day) + 18} y2={trunk - 30 + spread * 22} />;
              })}
              <circle className="nodedot" cx={x(d.day)} cy={trunk} r={d.day === selected ? 6 : 4} />
            </g>
          );
        })}
      </svg>
      <ol className="node-list">
        {decisions.map((d) => {
          const k = `t-node-${String(d.day)}`;
          return (
            <li key={d.day}>
              <button type="button" aria-pressed={d.day === selected} className={d.day === selected ? "node-btn selected" : "node-btn"} onClick={() => { onPick(d.day); }} title={triggers[d.reason] ?? d.reason}>
                <span data-testid={k}>day {d.day}</span>{" · "}
                <span data-testid={`${k}-plans`}>{count(d.candidates.length)} plans</span>{" · chose "}
                <code data-testid={`${k}-chosen`}>{d.chosen_plan_id ?? DASH}</code>
              </button>
            </li>
          );
        })}
      </ol>
      <p className="small">Stubs show up to 12 simulated plans per decision; the bold stub is the chosen one.</p>
    </section>
  );
}

function DecisionPanel({
  dec, days, name, display, triggers, metric, readDay, isD,
}: {
  dec: WebDecision; days: ActualDay[]; name: string; display: Display; triggers: Record<string, string>;
  metric: Metric; readDay: number; isD: boolean;
}) {
  const md = display.ml_decimals;
  const ud = display.world_usd_decimals;
  const sd = display.score_decimals;
  const ml = (x: number) => grouped(x, md);
  const money = (x: number) => `$${grouped(x, ud)}`;
  const first = dec.day;
  const lastDay = days.length - 1;
  const spentBefore = first > 0 ? (days[first - 1]?.spend_usd ?? 0) : 0;
  const span = days.slice(first);
  const actual: Record<Metric, number[]> = {
    storage: span.map((d) => d.storage_ml),
    unmet: span.map((d) => d.unmet_essential_ml),
    spend: span.map((d) => d.spend_usd - spentBefore),
  };
  const shown = fanPlans(dec.candidates, display.fan_plans);
  const pick = (c: WebCandidate, m: Metric): FanData => {
    const field = { storage: "storage_ml", unmet: "unmet_essential_ml", spend: "spend_usd" } as const;
    return {
      band: c.bands ? c.bands[field[m]] : null,
      examples: c.bands ? [] : c.examples.map((e) => e[field[m]]),
      actual: actual[m],
    };
  };
  const yMax = Math.max(
    ...actual[metric],
    ...shown.flatMap((c) => {
      const f = pick(c, metric);
      return [...(f.band?.hi ?? []), ...f.examples.flat()];
    }),
  );
  const i = readDay - first;
  const cell = (c: WebCandidate, m: Metric) => {
    const f = m === "spend" ? money : ml;
    const field = { storage: "storage_ml", unmet: "unmet_essential_ml", spend: "spend_usd" } as const;
    if (c.bands) {
      const b = c.bands[field[m]];
      return `${f(b.lo[i] ?? NaN)} / ${f(b.mid[i] ?? NaN)} / ${f(b.hi[i] ?? NaN)}`;
    }
    return c.examples.map((e) => f(e[field[m]][i] ?? NaN)).join("; ");
  };
  const a = days[readDay];
  return (
    <section className="decision-panel" aria-label={`Decision on day ${String(first)}`}>
      <h2 data-testid="t-dec-title">Decision on day {first}: {triggers[dec.reason] ?? dec.reason}</h2>
      <p>
        <b>Actually applied:</b>{" "}
        <span data-testid="t-dec-actions">
          {dec.actions.length === 0 ? "none" : dec.actions.map((x, j) => `${actionText(x)} (${dec.outcomes[j] ?? ""})`).join("; ")}
        </span>
        ; world gate: <span data-testid="t-dec-gate">{dec.gate_accepted ? "accepted" : "rejected"}</span>; rollouts used:{" "}
        <span data-testid="t-dec-rollouts">{count(dec.rollouts_used)}</span>
        {isD && <> · <a href={`#console/${name}`}>the agent's reasoning for this episode</a></>}
      </p>
      {dec.candidates.length === 0 ? (
        <p data-testid="t-dec-empty">No plans were simulated at this decision.</p>
      ) : (
        <>
          <div className="metric-switch" role="group" aria-label="Measure shown in the fan charts">
            {METRICS.map((mm) => (
              <button key={mm.key} type="button" aria-pressed={metric === mm.key} onClick={() => { go(name, first, readDay, mm.key); }}>
                {mm.label}
              </button>
            ))}
          </div>
          <p className="legend fan-legend">
            <span className="key key-actual">actual history (includes every later decision)</span>
            <span className="key key-median">hypothetical median</span>
            <span className="key key-band">hypothetical p10–p90</span>
            <span className="key key-example">hypothetical sample (plans with ≤ 2 samples)</span>
          </p>
          <p className="small">
            {METRICS.find((mm) => mm.key === metric)?.label} ({METRICS.find((mm) => mm.key === metric)?.unit}), day {first} to{" "}
            {lastDay}. Showing {shown.length} of {dec.candidates.length} plans: the best by mean score, plus the chosen
            one. Every plan is in the table below. The futures ran on the controller's own model of the world, so they
            differ from the actual history through model error, chance and later decisions.
          </p>
          <div className="fans">
            {shown.map((c) => (
              <FanChart
                key={c.plan_id}
                title={c.plan_id}
                chosen={c.chosen}
                first={first}
                data={pick(c, metric)}
                yMax={yMax}
                day={readDay}
                onDay={(d) => { go(name, first, d, metric); }}
              />
            ))}
          </div>
          <label className="scrubber">
            Read the values on day <b data-testid="t-r-day">day {readDay}</b>
            <input
              type="range"
              min={first}
              max={lastDay}
              value={readDay}
              aria-label="Day to read the values on"
              onChange={(ev) => { go(name, first, Number(ev.target.value), metric); }}
            />
          </label>
          <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit">
            <table className="readout">
              <caption>Values on that day: p10 / median / p90 across the plan's samples (or each sample, for plans with ≤ 2)</caption>
              <thead><tr><th>plan</th><th>storage (ML)</th><th>essential unmet (ML)</th><th>spent since decision</th></tr></thead>
              <tbody>
                {shown.map((c) => (
                  <tr key={c.plan_id} className={c.chosen ? "chosen" : ""}>
                    <th scope="row"><code>{c.plan_id}</code> <span className="small">hypothetical</span></th>
                    <td data-testid={`t-r-${c.plan_id}-storage`}>{cell(c, "storage")}</td>
                    <td data-testid={`t-r-${c.plan_id}-unmet`}>{cell(c, "unmet")}</td>
                    <td data-testid={`t-r-${c.plan_id}-spend`}>{cell(c, "spend")}</td>
                  </tr>
                ))}
                {a && (
                  <tr className="actual-row">
                    <th scope="row">actual history</th>
                    <td data-testid="t-r-actual-storage">{ml(a.storage_ml)}</td>
                    <td data-testid="t-r-actual-unmet">{ml(a.unmet_essential_ml)}</td>
                    <td data-testid="t-r-actual-spend">{money(a.spend_usd - spentBefore)}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit">
            <table>
              <caption>All {dec.candidates.length} simulated plans at this decision, by mean score (lower is better; hypothetical)</caption>
              <thead><tr><th>plan</th><th>samples</th><th>mean score</th><th>p10</th><th>p90</th><th>status</th></tr></thead>
              <tbody>
                {byScore(dec.candidates).map((c) => {
                  const ck = `t-c-${c.plan_id}`;
                  return (
                    <tr key={c.plan_id} className={c.chosen ? "chosen" : ""}>
                      <th scope="row"><code>{c.plan_id}</code></th>
                      <td data-testid={`${ck}-n`}>{count(c.n_samples)}</td>
                      <td data-testid={`${ck}-mean`}>{fixed(c.mean_score, sd)}</td>
                      <td data-testid={`${ck}-p10`}>{fixed(c.p10_score, sd)}</td>
                      <td data-testid={`${ck}-p90`}>{fixed(c.p90_score, sd)}</td>
                      <td data-testid={`${ck}-status`}>{c.chosen ? "chosen" : "not chosen"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
