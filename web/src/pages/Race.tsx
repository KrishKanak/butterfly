import { useEffect, useMemo, useState } from "react";
import { CityMap } from "../components/CityMap";
import type { Display, EpisodeIndex, IndexEntry, WebEpisode } from "../lib/data";
import { loadEpisode } from "../lib/data";
import { familyName, fixed, grouped, nice } from "../lib/format";

const RACE = ["A+", "B", "C", "D"] as const;
const NAME: Record<string, string> = {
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

const vkey = (v: string) => v.replaceAll("+", "plus");
const stem = (file: string) => file.replace(/^episodes\//, "").replace(/\.json$/, "");

/** #race/<family>-<seed>/<day> (A+, B, C and D side by side) or #city/<episode>/<day> (one episode). */
export interface RaceRoute { mode: "race" | "city"; target: string | null; day: number | null }

export function parseRaceArg(mode: "race" | "city", arg: string | null): RaceRoute {
  const parts = (arg ?? "").split("/");
  const day = parts[1] !== undefined && /^\d+$/.test(parts[1]) ? Number(parts[1]) : null;
  return { mode, target: parts[0] ? decodeURIComponent(parts[0]) : null, day };
}

function useEpisodes(entries: IndexEntry[]) {
  const key = entries.map((e) => e.file).join("|");
  // The effect depends on the file list only (``key``), not on the array's identity.
  const [state, setState] = useState<{ key: string; eps: WebEpisode[] } | { key: string; error: string } | null>(null);
  useEffect(() => {
    let live = true;
    Promise.all(key.split("|").filter(Boolean).map((f) => loadEpisode(f)))
      .then((eps) => { if (live) setState({ key, eps }); })
      .catch((e: unknown) => { if (live) setState({ key, error: String(e) }); });
    return () => { live = false; };
  }, [key]);
  return state?.key === key ? state : null;
}

/** City view and planner race (SPEC §10, v0.5; B added at the owner's request): replays of exported episodes, nothing simulated here. */
export function Race({ index, display, route }: { index: EpisodeIndex | null; display: Display; route: RaceRoute }) {
  const episodes = index?.episodes ?? [];
  const worlds = [...new Map(episodes.map((e) => [`${e.family}-${String(e.seed)}`, e])).values()];
  const raceWorld = route.mode === "race"
    ? (route.target ? worlds.find((x) => `${x.family}-${String(x.seed)}` === route.target) : worlds[0])
    : undefined;
  const cityEp = route.mode === "city" ? episodes.find((x) => stem(x.file) === route.target) : undefined;
  const notFound = route.mode === "race" ? route.target !== null && !raceWorld : !cityEp;
  const entries: IndexEntry[] = raceWorld
    ? RACE.map((v) => episodes.find((e) => e.family === raceWorld.family && e.seed === raceWorld.seed && e.variant === v)).filter((e): e is IndexEntry => e !== undefined)
    : cityEp ? [cityEp] : [];
  const anyEp = raceWorld ?? cityEp;
  const worldKey = anyEp ? `${anyEp.family}-${String(anyEp.seed)}` : "";
  const loaded = useEpisodes(entries);
  const base = route.mode === "race" ? `#race/${worldKey}` : `#city/${route.target ?? ""}`;

  if (episodes.length === 0) return <main><h1>City view</h1><p data-testid="race-empty">No episodes exported.</p></main>;
  return (
    <main className="race">
      <header className="page-head">
        <h1>{route.mode === "race" ? "Planner race" : "City view"}</h1>
        <p className="lede">
          {route.mode === "race"
            ? "A+, B, C and D on the same world, side by side, replayed day by day from their exports with one shared day. Nothing is simulated here: this is the actual history of each episode."
            : "One episode replayed day by day on a map of the city water system, from its export. This is the actual history, not a forecast."}
        </p>
        {route.mode === "race" && (
          <label className="picker">
            World{" "}
            <select aria-label="World" value={worldKey} onChange={(ev) => { window.location.hash = `#race/${ev.target.value}/0`; }}>
              {worlds.map((w) => (
                <option key={`${w.family}-${String(w.seed)}`} value={`${w.family}-${String(w.seed)}`}>
                  {`${familyName(w.family)}, seed ${String(w.seed)}: ${w.roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}`}
                </option>
              ))}
            </select>
          </label>
        )}
      </header>
      {notFound ? (
        <p className="status-line error" role="alert" data-testid="race-not-found">Nothing exported is named “{route.target}”.</p>
      ) : loaded === null ? (
        <p className="status-line">Loading…</p>
      ) : "error" in loaded ? (
        <p className="status-line error" role="alert">Could not load the episodes: {loaded.error}</p>
      ) : (
        <Panels eps={loaded.eps} display={display} day={route.day ?? 0} base={base} race={route.mode === "race"} />
      )}
    </main>
  );
}

function Panels({ eps, display, day, base, race }: { eps: WebEpisode[]; display: Display; day: number; base: string; race: boolean }) {
  const last = Math.min(...eps.map((e) => e.actual.days.length - 1));
  const d = Math.max(0, Math.min(day, last));
  const [playing, setPlaying] = useState(false);
  const running = playing && d < last; // playback stops by itself on the last day
  const goto = (n: number) => { window.location.hash = `${base}/${String(Math.max(0, Math.min(n, last)))}`; };
  const ms = display.race_ms_per_day;
  useEffect(() => {
    if (!running) return;
    const t = window.setTimeout(() => { window.location.hash = `${base}/${String(d + 1)}`; }, ms);
    return () => { window.clearTimeout(t); };
  }, [running, d, base, ms]);
  const scales = useMemo(() => {
    const all = eps.flatMap((e) => e.actual.days);
    return { inflow: Math.max(...all.map((x) => x.inflow_ml)), imp: Math.max(...all.map((x) => x.import_received_ml)) };
  }, [eps]);
  return (
    <>
      <div className="race-controls">
        <button type="button" onClick={() => { if (!running && d >= last) goto(0); setPlaying(!running); }} aria-pressed={running}>{running ? "❚❚ Pause" : "▶ Play"}</button>
        <button type="button" onClick={() => { setPlaying(false); goto(d - 1); }} aria-label="Previous day">◀</button>
        <button type="button" onClick={() => { setPlaying(false); goto(d + 1); }} aria-label="Next day">▶︎</button>
        <input type="range" min={0} max={last} value={d} aria-label="Day" onChange={(ev) => { setPlaying(false); goto(Number(ev.target.value)); }} />
        <b data-testid="r-day">day {d}</b>
      </div>
      {race && <p className="small">One world only. The comparison over all 120 test worlds, with intervals, is on the <a href="#results">Results</a> page.</p>}
      <div className={race ? "race-grid" : "race-grid single"}>
        {eps.map((ep) => <Panel key={ep.meta.variant} ep={ep} day={d} display={display} scales={scales} />)}
      </div>
    </>
  );
}

function Panel({ ep, day, display, scales }: { ep: WebEpisode; day: number; display: Display; scales: { inflow: number; imp: number } }) {
  const m = ep.meta;
  const days = ep.actual.days;
  const today = days[day];
  const k = `r-${vkey(m.variant)}`;
  const md = display.ml_decimals;
  const ud = display.world_usd_decimals;
  const pd = display.world_pct_decimals;
  const ml = (x: number) => `${grouped(x, md)} ML`;
  const money = (x: number) => `$${grouped(x, ud)}`;
  // Running totals: the exported daily values summed left to right (as replay/expected.py does).
  let unmetCum = 0;
  let failedOn: number | null = null;
  for (const x of days.slice(0, day + 1)) {
    unmetCum += x.unmet_essential_ml;
    if (x.failure_event && failedOn === null) failedOn = x.day;
  }
  if (!today) return null;
  const name = `${m.family}-${String(m.seed)}-${vkey(m.variant)}`;
  return (
    <section className="race-panel" aria-label={NAME[m.variant] ?? m.variant}>
      <h2>{NAME[m.variant] ?? m.variant}</h2>
      <CityMap
        day={today}
        capacity={m.capacity_ml}
        maxInflow={scales.inflow}
        maxImport={scales.imp}
        districts={m.district_ids}
        failedOn={failedOn}
        label={`${NAME[m.variant] ?? m.variant}, day ${String(day)}: map of the water system; values listed beside it`}
      />
      <dl className="facts race-facts">
        <div><dt>storage</dt><dd><span data-testid={`${k}-storage`}>{ml(today.storage_ml)}</span> (<span data-testid={`${k}-storage-pct`}>{fixed((100 * today.storage_ml) / m.capacity_ml, pd)}%</span> of capacity)</dd></div>
        <div><dt>inflow today</dt><dd data-testid={`${k}-inflow`}>{ml(today.inflow_ml)}</dd></div>
        <div><dt>restriction</dt><dd data-testid={`${k}-restriction`}>level {today.restriction}</dd></div>
        <div><dt>imported today</dt><dd data-testid={`${k}-import`}>{ml(today.import_received_ml)}</dd></div>
        <div><dt>essential unmet so far</dt><dd data-testid={`${k}-unmet-cum`}>{ml(unmetCum)}</dd></div>
        <div><dt>spent so far</dt><dd data-testid={`${k}-spend`}>{money(today.spend_usd)}</dd></div>
        <div><dt>budget left</dt><dd data-testid={`${k}-budget`}>{money(today.budget_usd)}</dd></div>
        <div><dt>pipe failure</dt><dd data-testid={`${k}-failure`}>{failedOn === null ? "none yet" : `since day ${String(failedOn)}`}</dd></div>
      </dl>
      <table className="race-districts">
        <caption>Share of each district's demand supplied today (after restrictions)</caption>
        <tbody>
          {m.district_ids.map((dist, i) => {
            const dem = (today.demand_essential_ml[i] ?? 0) + (today.demand_discretionary_ml[i] ?? 0);
            const srv = (today.served_essential_ml[i] ?? 0) + (today.served_discretionary_ml[i] ?? 0);
            return (
              <tr key={dist}>
                <th scope="row">{nice(dist)}</th>
                <td data-testid={`${k}-dist-${dist}`}>{dem <= 0 ? "—" : `${fixed((100 * srv) / dem, pd)}%`}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="small">
        Episode score at the end (lower is better): <b data-testid={`${k}-score`}>{fixed(m.raw_score, display.score_decimals)}</b> ·{" "}
        <a href={`#world/${name}`}>World page</a>
        {m.variant === "C" || m.variant === "D" ? <> · <a href={`#timeline/${name}`}>Timeline</a></> : null}
      </p>
    </section>
  );
}
