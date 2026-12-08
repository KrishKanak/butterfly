import { useEffect, useState } from "react";
import { DayChart } from "../components/DayChart";
import type { ActualDay, Display, EpisodeIndex, IndexEntry, WebEpisode } from "../lib/data";
import { loadEpisode } from "../lib/data";
import { count, familyName, fixed, grouped, nice, seqsum, signed } from "../lib/format";

const VARIANT_TEXT: Record<string, string> = {
  A: "A: rule-based controller",
  "A+": "A+: tuned static rule",
  B: "B: LLM, no simulation",
  C: "C: search over simulated futures",
  D: "D: LLM with simulation",
};

const ROLE_TEXT: Record<string, string> = {
  median: "median D − C in its family (raw score)",
  largest_loss: "D's largest loss to C, the failure example",
  largest_win: "D's largest win over C",
};

const TIMES = "×";

function stem(file: string): string {
  return file.replace(/^episodes\//, "").replace(/\.json$/, "");
}

function totals(d: ActualDay): { demand: number; served: number } {
  // Same order as replay/expected.py's day_totals.
  return {
    demand: seqsum(d.demand_essential_ml) + seqsum(d.demand_discretionary_ml),
    served: seqsum(d.served_essential_ml) + seqsum(d.served_discretionary_ml),
  };
}

/** World page (SPEC §10): what actually happened in one episode, day by day. */
export function World({ index, display, triggers, selected }: { index: EpisodeIndex | null; display: Display; triggers: Record<string, string>; selected: string | null }) {
  const episodes = index?.episodes ?? [];
  const notFound = selected !== null && !episodes.some((e) => stem(e.file) === selected);
  const current: IndexEntry | null = notFound
    ? null
    : (episodes.find((e) => stem(e.file) === selected) ?? episodes.find((e) => e.variant === "D") ?? null);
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
    return <main><h1>World</h1><p data-testid="world-empty">No episodes exported.</p></main>;
  }
  const worlds = [...new Map(episodes.map((e) => [`${e.family}-${String(e.seed)}`, e])).values()];
  return (
    <main className="world">
      <header className="page-head">
        <h1>World</h1>
        <p className="lede">
          What actually happened in one episode: the reservoir, supply against demand, the budget, restrictions and
          alerts, day by day. This is the real simulated history, not a forecast or a hypothetical branch.
        </p>
        <label className="picker">
          Episode{" "}
          <select
            aria-label="Episode"
            value={current ? stem(current.file) : ""}
            onChange={(ev) => { window.location.hash = `#world/${ev.target.value}`; }}
          >
            {worlds.map((w) => (
              <optgroup key={`${w.family}-${String(w.seed)}`} label={`${familyName(w.family)}, seed ${String(w.seed)}: ${w.roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}`}>
                {episodes.filter((e) => e.family === w.family && e.seed === w.seed).map((e) => (
                  <option key={e.file} value={stem(e.file)}>
                    {`${familyName(e.family)} ${String(e.seed)}: ${VARIANT_TEXT[e.variant] ?? e.variant}`}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </header>
      {notFound ? (
        <p className="status-line error" role="alert" data-testid="world-not-found">
          No exported episode is named “{selected}”. Pick one from the list above.
        </p>
      ) : current === null ? null : state === null || state.file !== current.file ? (
        <p className="status-line">Loading episode…</p>
      ) : "error" in state ? (
        <p className="status-line error" role="alert">Could not load the episode: {state.error}</p>
      ) : (
        <WorldView ep={state.ep} display={display} triggers={triggers} file={current.file} roles={current.roles} />
      )}
    </main>
  );
}

function WorldView({ ep, display, triggers, file, roles }: { ep: WebEpisode; display: Display; triggers: Record<string, string>; file: string; roles: string[] }) {
  const md = display.ml_decimals;
  const ud = display.world_usd_decimals;
  const pd = display.world_pct_decimals;
  const fd = display.factor_decimals;
  const ml = (x: number) => `${grouped(x, md)} ML`;
  const money = (x: number) => `$${grouped(x, ud)}`;
  const m = ep.meta;
  const days = ep.actual.days;
  const last = days[days.length - 1];
  const tot = days.map(totals);
  const decisionDays = ep.decisions.map((d) => ({ day: d.day, label: `day ${String(d.day)}: decision (${d.reason})` }));
  const alertDays = ep.actual.alerts.map((a) => ({ day: a.day, label: `day ${String(a.day)}: ${a.message}` }));
  const h = ep.hidden_truth;
  const name = stem(file);
  const who = m.variant === "B" || m.variant === "D" ? "planner" : "controller";
  const decisionReason = new Map(ep.decisions.map((d) => [d.day, d.reason]));
  const day = (d: number): ActualDay | undefined => days[d];
  if (!last) return <p>This episode has no days.</p>;
  return (
    <>
      <section className="summary" aria-label="Episode summary">
        <dl className="facts">
          <div><dt>world</dt><dd>{familyName(m.family)}, seed {m.seed}, {m.mismatch} mismatch</dd></div>
          <div><dt>world chosen as</dt><dd>{roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}</dd></div>
          <div><dt>controller</dt><dd>{VARIANT_TEXT[m.variant] ?? m.variant}</dd></div>
          <div><dt>episode score (lower is better)</dt><dd data-testid="w-score">{fixed(m.raw_score, display.score_decimals)}</dd></div>
          <div><dt>reservoir capacity</dt><dd data-testid="w-capacity">{ml(m.capacity_ml)}</dd></div>
          <div><dt>storage at the end</dt><dd data-testid="w-final-storage">{ml(last.storage_ml)}</dd></div>
          <div><dt>essential demand unmet (total)</dt><dd data-testid="w-unmet-essential">{ml(m.terms.unmet_essential_ml ?? NaN)}</dd></div>
          <div><dt>discretionary demand curtailed (total)</dt><dd data-testid="w-curtailed">{ml(m.terms.curtailed_discretionary_ml ?? NaN)}</dd></div>
          <div><dt>water imported (total)</dt><dd data-testid="w-imports">{ml(seqsum(days.map((d) => d.import_received_ml)))}</dd></div>
          <div><dt>highest restriction level</dt><dd data-testid="w-max-restriction">{count(Math.max(...days.map((d) => d.restriction)))}</dd></div>
          <div><dt>money spent</dt><dd data-testid="w-spend">{money(last.spend_usd)}</dd></div>
          <div><dt>budget left at the end</dt><dd data-testid="w-final-budget">{money(last.budget_usd)}</dd></div>
        </dl>
        <p className="small">
          {(m.variant === "B" || m.variant === "D") && <><a href={`#console/${name}`}>What the agent did in this episode</a> · </>}
          Ticks under the storage, budget and restriction charts mark decision days; under the supply chart they
          mark alert days. Hover a chart for that day's values; all values are in the day table below.
        </p>
      </section>

      <section aria-label="Charts" className="charts">
        <DayChart
          testid="chart-storage"
          title="Reservoir storage"
          unit="ML, end of day"
          series={[{ key: "storage", label: "storage", values: days.map((d) => d.storage_ml), kind: "main" }]}
          refLine={{ value: m.capacity_ml, label: "capacity" }}
          markers={decisionDays}
          tooltip={(d) => {
            const r = day(d);
            return r ? `day ${String(d)}: storage ${ml(r.storage_ml)} (the ${who} saw ${ml(r.observed_storage_ml)} that morning)` : "";
          }}
        />
        <DayChart
          testid="chart-supply"
          title="Water supplied against demand after restrictions, all districts"
          unit="ML per day"
          series={[
            { key: "demand", label: "demand after restrictions (dashed)", values: tot.map((t) => t.demand), kind: "reference" },
            { key: "served", label: "supplied", values: tot.map((t) => t.served), kind: "main" },
          ]}
          markers={alertDays}
          tooltip={(d) => {
            const r = day(d);
            const t = tot[d];
            return r && t ? `day ${String(d)}: demand ${ml(t.demand)}, supplied ${ml(t.served)}, essential unmet ${ml(r.unmet_essential_ml)}` : "";
          }}
        />
        <DayChart
          testid="chart-budget"
          title="Budget left"
          unit="$"
          series={[{ key: "budget", label: "budget", values: days.map((d) => d.budget_usd), kind: "main", step: true }]}
          yMax={m.initial_budget_usd}
          markers={decisionDays}
          tooltip={(d) => {
            const r = day(d);
            return r ? `day ${String(d)}: budget left ${money(r.budget_usd)}, spent so far ${money(r.spend_usd)}` : "";
          }}
        />
        <DayChart
          testid="chart-restriction"
          title="Restriction level"
          unit="0 = none, 3 = strictest"
          series={[{ key: "restriction", label: "restriction", values: days.map((d) => d.restriction), kind: "main", step: true }]}
          yMax={3}
          markers={decisionDays}
          tooltip={(d) => {
            const r = day(d);
            return r ? `day ${String(d)}: restriction level ${count(r.restriction)}` : "";
          }}
        />
      </section>

      <section aria-label="Alerts">
        <h2>Alerts</h2>
        {ep.actual.alerts.length === 0 ? (
          <p data-testid="w-alerts-none">No alerts in this episode.</p>
        ) : (
          <ul className="alerts">
            {ep.actual.alerts.map((a, i) => (
              <li key={i} className={`alert alert-${a.kind}`}>
                <span className="alert-day" data-testid={`w-alert-${String(i)}-day`}>day {a.day}</span>{" "}
                <span data-testid={`w-alert-${String(i)}-msg`}>{a.message}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section aria-label="Districts">
        <h2>Districts over the 90 days</h2>
        <div className="scroll-x"><table>
          <caption>
            Essential demand is served first. Discretionary demand is shown after restrictions: the water restrictions
            curtailed is not in it (see "discretionary demand curtailed" above).
          </caption>
          <thead>
            <tr><th>district</th><th>essential demand</th><th>essential supplied</th><th>discretionary demand after restrictions</th><th>discretionary supplied</th></tr>
          </thead>
          <tbody>
            {m.district_ids.map((dist, i) => {
              const k = `w-dist-${dist}`;
              const col = (f: (d: ActualDay) => number[]) => ml(seqsum(days.map((d) => f(d)[i] ?? 0)));
              return (
                <tr key={dist}>
                  <th scope="row">{nice(dist)}</th>
                  <td data-testid={`${k}-demand-ess`}>{col((d) => d.demand_essential_ml)}</td>
                  <td data-testid={`${k}-served-ess`}>{col((d) => d.served_essential_ml)}</td>
                  <td data-testid={`${k}-demand-disc`}>{col((d) => d.demand_discretionary_ml)}</td>
                  <td data-testid={`${k}-served-disc`}>{col((d) => d.served_discretionary_ml)}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      </section>

      <details className="daytable">
        <summary>Day table (every value in the charts, and the decision days)</summary>
        <div className="scroll-x"><table>
          <thead>
            <tr>
              <th>day</th><th>storage (ML)</th><th>{who} saw (ML)</th><th>inflow (ML)</th><th>demand after restrictions (ML)</th>
              <th>supplied (ML)</th><th>essential unmet (ML)</th><th>imported (ML)</th><th>restriction</th>
              <th>satisfaction</th><th>budget left</th><th>spent so far</th><th>decision (trigger)</th>
            </tr>
          </thead>
          <tbody>
            {days.map((d, i) => {
              const k = `w-day-${String(d.day)}`;
              const t = tot[i] ?? { demand: 0, served: 0 };
              return (
                <tr key={d.day}>
                  <th scope="row">{d.day}</th>
                  <td data-testid={`${k}-storage`}>{grouped(d.storage_ml, md)}</td>
                  <td data-testid={`${k}-observed`}>{grouped(d.observed_storage_ml, md)}</td>
                  <td data-testid={`${k}-inflow`}>{grouped(d.inflow_ml, md)}</td>
                  <td data-testid={`${k}-demand`}>{grouped(t.demand, md)}</td>
                  <td data-testid={`${k}-served`}>{grouped(t.served, md)}</td>
                  <td data-testid={`${k}-unmet`}>{grouped(d.unmet_essential_ml, md)}</td>
                  <td data-testid={`${k}-import`}>{grouped(d.import_received_ml, md)}</td>
                  <td data-testid={`${k}-restriction`}>{count(d.restriction)}</td>
                  <td data-testid={`${k}-satisfaction`}>{fixed(d.satisfaction, display.satisfaction_decimals)}</td>
                  <td data-testid={`${k}-budget`}>{money(d.budget_usd)}</td>
                  <td data-testid={`${k}-spend`}>{money(d.spend_usd)}</td>
                  <td>{decisionReason.has(d.day) && <span data-testid={`${k}-decision`}>{triggers[decisionReason.get(d.day) ?? ""] ?? decisionReason.get(d.day)}</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      </details>

      <section className="hidden-truth" aria-label="Hidden world data">
        <h2>Hidden world data <span className="tag tag-caveat">never seen by the planner</span></h2>
        <p className="small">{h.notice}</p>
        <dl className="facts">
          <div><dt>model mismatch level</dt><dd data-testid="w-h-level">{h.mismatch.level}</dd></div>
          <div><dt>planner's leakage error (relative)</dt><dd data-testid="w-h-leakage">{signed(100 * h.mismatch.leakage_error, pd, "", "%")}</dd></div>
          <div><dt>planner's demand-elasticity error (relative)</dt><dd data-testid="w-h-elasticity">{signed(100 * h.mismatch.elasticity_error, pd, "", "%")}</dd></div>
          <div><dt>bias of the planner's inflow forecast (relative)</dt><dd data-testid="w-h-forecast-bias">{signed(100 * h.mismatch.forecast_bias, pd, "", "%")}</dd></div>
          <div><dt>repairs took longer than the planning model expected</dt><dd data-testid="w-h-repair-delays">{m.repair_ids.map((r, i) => `${nice(r)} +${String(h.mismatch.repair_delay_days[i] ?? "")} d`).join(", ")}</dd></div>
          <div>
            <dt>pipe failure</dt>
            <dd data-testid="w-h-failure">
              {h.failure === null
                ? "none"
                : `day ${String(h.failure.day)}; leakage +${fixed(100 * h.failure.leakage_increase, pd)} points; main capacity ${TIMES} ${fixed(h.failure.q_max_factor, fd)}`}
            </dd>
          </div>
          <div>
            <dt>demand surge</dt>
            <dd data-testid="w-h-surge">
              {h.surge === null
                ? "none"
                : `days ${String(h.surge.start_day)}–${String(h.surge.start_day + h.surge.duration_days - 1)}; demand ${TIMES} ${fixed(h.surge.multiplier, fd)}`}
            </dd>
          </div>
        </dl>
      </section>
    </>
  );
}
