import { useEffect, useState } from "react";
import { type Bundle, type EpisodeIndex, loadBundle, loadIndex } from "./lib/data";
import { Results } from "./pages/Results";

type State = { kind: "loading" } | { kind: "error"; message: string } | { kind: "ready"; bundle: Bundle; index: EpisodeIndex | null };

export function App() {
  const [state, setState] = useState<State>({ kind: "loading" });
  useEffect(() => {
    Promise.all([loadBundle(), loadIndex()])
      .then(([bundle, index]) => { setState({ kind: "ready", bundle, index }); })
      .catch((e: unknown) => { setState({ kind: "error", message: String(e) }); });
  }, []);

  return (
    <div className="app">
      <nav className="topnav" aria-label="Pages">
        <span className="brand">BUTTERFLY</span>
        <a href="#results" aria-current="page">Results</a>
      </nav>
      {state.kind === "ready" && state.bundle.fixture && (
        <div className="fixture-banner" role="alert" data-fixture="true">
          FIXTURE DATA (synthetic, for automated checks): these are not results.
        </div>
      )}
      {state.kind === "loading" && <p className="status-line">Loading results…</p>}
      {state.kind === "error" && <p className="status-line error" role="alert">Could not load the results: {state.message}</p>}
      {state.kind === "ready" && <Results bundle={state.bundle} index={state.index} />}
    </div>
  );
}
