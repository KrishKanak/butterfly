import { useEffect, useRef, useState } from "react";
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
  // Narrow screens: the page links sit behind a disclosure button (CSS shows the button and hides
  // the closed list below 700 px; wider screens show the links inline and never the button).
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    Promise.all([loadBundle(), loadIndex()])
      .then(([bundle, index]) => { setState({ kind: "ready", bundle, index }); })
      .catch((e: unknown) => { setState({ kind: "error", message: String(e) }); });
    const onHash = () => {
      setRoute(parseHash(window.location.hash));
      setMenuOpen(false);
    };
    window.addEventListener("hashchange", onHash);
    return () => { window.removeEventListener("hashchange", onHash); };
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMenuOpen(false);
        menuButton.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); };
  }, [menuOpen]);

  const link = (page: Route["page"], label: string, active: boolean) => (
    <li>
      <a href={`#${page}`} aria-current={active ? "page" : undefined} onClick={() => { setMenuOpen(false); }}>{label}</a>
    </li>
  );
  return (
    <div className="app">
      <nav className="topnav" aria-label="Pages">
        <a className="brand" href="#results">BUTTERFLY</a>
        <button
          ref={menuButton}
          type="button"
          className="menu-button"
          aria-expanded={menuOpen}
          aria-controls="page-links"
          onClick={() => { setMenuOpen((o) => !o); }}
        >
          Menu
        </button>
        <ul id="page-links" className={menuOpen ? "page-links open" : "page-links"}>
          {link("results", "Results", route.page === "results")}
          {link("world", "World", route.page === "world")}
          {link("timeline", "Timeline explorer", route.page === "timeline")}
          {link("console", "Agent console", route.page === "console")}
          {link("race", "City & race", route.page === "race" || route.page === "city")}
        </ul>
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
