import { useEffect, useState } from "react";
import { type Bundle, type EpisodeIndex, loadBundle, loadIndex } from "./lib/data";
import { Console } from "./pages/Console";
import { Race, parseRaceArg } from "./pages/Race";
import { Results } from "./pages/Results";
import { Timeline, parseTimelineArg } from "./pages/Timeline";
import { World } from "./pages/World";

type State = { kind: "loading" } | { kind: "error"; message: string } | { kind: "ready"; bundle: Bundle; index: EpisodeIndex | null };

interface Route { page: "results" | "console" | "world" | "timeline" | "race" | "city"; arg: string | null }

function parseHash(hash: string): Route {
  const h = hash.replace(/^#/, "");
  const cut = h.indexOf("/");
  const page = cut < 0 ? h : h.slice(0, cut);
  const rest = cut < 0 ? "" : h.slice(cut + 1);
  if (page === "timeline" || page === "race" || page === "city") return { page, arg: rest || null };
  const a = rest ? decodeURIComponent(rest) : null;
  if (page === "console" || page === "world") return { page, arg: a };
  return { page: "results", arg: null };
}

export function App() {
  const [state, setState] = useState<State>({ kind: "loading" });
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    Promise.all([loadBundle(), loadIndex()])
      .then(([bundle, index]) => { setState({ kind: "ready", bundle, index }); })
      .catch((e: unknown) => { setState({ kind: "error", message: String(e) }); });
    const onHash = () => { setRoute(parseHash(window.location.hash)); };
    window.addEventListener("hashchange", onHash);
    return () => { window.removeEventListener("hashchange", onHash); };
  }, []);

  const link = (page: Route["page"], label: string) => (
    <a href={`#${page}`} aria-current={route.page === page ? "page" : undefined}>{label}</a>
  );
  return (
    <div className="app">
      <nav className="topnav" aria-label="Pages">
        <span className="brand">BUTTERFLY</span>
        {link("results", "Results")}
        {link("world", "World")}
        {link("timeline", "Timeline explorer")}
        {link("console", "Agent console")}
        {link("race", "City & race")}
      </nav>
      {state.kind === "ready" && state.bundle.fixture && (
        <div className="fixture-banner" role="alert" data-fixture="true">
          FIXTURE DATA (synthetic, for automated checks): these are not results.
        </div>
      )}
      {state.kind === "loading" && <p className="status-line">Loading…</p>}
      {state.kind === "error" && <p className="status-line error" role="alert">Could not load the data: {state.message}</p>}
      {state.kind === "ready" && route.page === "results" && <Results bundle={state.bundle} index={state.index} />}
      {state.kind === "ready" && route.page === "world" && (
        <World index={state.index} display={state.bundle.display} triggers={state.bundle.triggers} selected={route.arg} />
      )}
      {state.kind === "ready" && route.page === "timeline" && (
        <Timeline index={state.index} display={state.bundle.display} triggers={state.bundle.triggers} route={parseTimelineArg(route.arg)} />
      )}
      {state.kind === "ready" && (route.page === "race" || route.page === "city") && (
        <Race index={state.index} display={state.bundle.display} route={parseRaceArg(route.page, route.arg)} />
      )}
      {state.kind === "ready" && route.page === "console" && (
        <Console index={state.index} display={state.bundle.display} triggers={state.bundle.triggers} selected={route.arg} />
      )}
    </div>
  );
}
