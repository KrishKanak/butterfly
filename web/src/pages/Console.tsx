import { useEffect, useState } from "react";
import type { Display, EpisodeIndex, IndexEntry, WebEpisode } from "../lib/data";
import { loadEpisode } from "../lib/data";
import { DASH, actionText, count, familyName, fixed, latency, toolText, tokens, usd } from "../lib/format";

const ROLE_TEXT: Record<string, string> = {
  median: "median D − C in its family (raw score)",
  largest_loss: "D's largest loss to C, the failure example",
  largest_win: "D's largest win over C",
};

function stem(file: string): string {
  return file.replace(/^episodes\//, "").replace(/\.json$/, "");
}

/** The B and D episodes, one entry per world and variant. */
function llmEpisodes(index: EpisodeIndex): IndexEntry[] {
  return index.episodes.filter((e) => e.variant === "B" || e.variant === "D");
}

/** Agent console (SPEC §10): what the agent did at each decision, from the exported traces. */
export function Console({ index, display, triggers, selected }: { index: EpisodeIndex | null; display: Display; triggers: Record<string, string>; selected: string | null }) {
  const episodes = index ? llmEpisodes(index) : [];
  // An unknown episode name is reported, never silently replaced by another episode.
  const notFound = selected !== null && !episodes.some((e) => stem(e.file) === selected);
  const current = notFound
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

  if (!index || episodes.length === 0) {
    return <main><h1>Agent console</h1><p data-testid="console-empty">No episodes exported.</p></main>;
  }
  const worlds = [...new Map(episodes.map((e) => [`${e.family}-${String(e.seed)}`, e])).values()];

  return (
    <main className="console">
      <header className="page-head">
        <h1>Agent console</h1>
        <p className="lede">
          What the LLM planner did at each decision: the tools it called, the model calls, its rationale, and, for D,
          the candidate plans it simulated with their scores (lower is better). The simulated futures are
          hypothetical: they ran on the planner's own model of the world, not on what actually happened.
        </p>
        <label className="picker">
          Episode{" "}
          <select
            value={current ? stem(current.file) : ""}
            aria-label="Episode"
            onChange={(ev) => { window.location.hash = `#console/${ev.target.value}`; }}
            data-testid="console-picker"
          >
            {worlds.map((w) => (
              <optgroup key={`${w.family}-${String(w.seed)}`} label={`${familyName(w.family)}, seed ${String(w.seed)}: ${w.roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}`}>
                {episodes.filter((e) => e.family === w.family && e.seed === w.seed).map((e) => (
                  <option key={e.file} value={stem(e.file)}>
                    {`${familyName(e.family)} ${String(e.seed)}: ${e.variant === "D" ? "D (LLM + simulation)" : "B (LLM, no simulation)"}`}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </header>
      {notFound ? (
        <p className="status-line error" role="alert" data-testid="console-not-found">
          No exported episode is named “{selected}”. Pick one from the list above.
        </p>
      ) : current === null ? null : state === null || state.file !== current.file ? (
        <p className="status-line">Loading episode…</p>
      ) : "error" in state ? (
        <p className="status-line error" role="alert">Could not load the episode: {state.error}</p>
      ) : (
        <EpisodeView ep={state.ep} display={display} triggers={triggers} roles={current.roles} />
      )}
    </main>
  );
}

function EpisodeView({ ep, display, triggers, roles }: { ep: WebEpisode; display: Display; triggers: Record<string, string>; roles: string[] }) {
  const agent = ep.agent;
  if (!agent) return <p>This episode has no agent trace.</p>;
  const ud = display.usd_decimals;
  const sd = display.score_decimals;
  const byDay = new Map(ep.decisions.map((d) => [d.day, d]));
  // One flat pass in record order, like replay/expected.py, so the float sum is identical.
  const cost = agent.decisions.flatMap((a) => a.model_calls).reduce((s, m) => s + m.cost_usd, 0);
  return (
    <>
      <section className="summary" aria-label="Episode summary">
        <dl className="facts">
          <div><dt>world</dt><dd>{familyName(ep.meta.family)}, seed {ep.meta.seed}, {ep.meta.mismatch} mismatch</dd></div>
          <div><dt>world chosen as</dt><dd>{roles.map((r) => ROLE_TEXT[r] ?? r).join("; ")}</dd></div>
          <div><dt>variant</dt><dd>{ep.meta.variant === "D" ? "D: LLM with simulation" : "B: LLM without simulation"}</dd></div>
          <div><dt>model</dt><dd data-testid="c-model">{agent.model}</dd></div>
          <div><dt>episode score (lower is better)</dt><dd data-testid="c-score">{fixed(ep.meta.raw_score, sd)}</dd></div>
          <div><dt>decisions</dt><dd data-testid="c-decisions">{count(agent.decisions.length)}</dd></div>
          <div><dt>fallbacks to A+</dt><dd data-testid="c-fallbacks">{count(agent.decisions.filter((a) => a.source === "fallback").length)}</dd></div>
          <div><dt>rollouts used</dt><dd data-testid="c-rollouts">{count(agent.decisions.reduce((s, a) => s + a.rollouts_used, 0))}</dd></div>
          <div><dt>API cost (run's token counts × list prices)</dt><dd data-testid="c-cost">{usd(cost, ud + 2)}</dd></div>
        </dl>
        <p className="small">
          <a href={`#world/${stem(ep.meta.family + "-" + String(ep.meta.seed) + "-" + ep.meta.variant)}`}>What happened in this world (World page)</a>.{" "}
          Replayed exactly from the run ({ep.meta.run_id}, commit {ep.meta.run_git_commit?.slice(0, 8) ?? DASH}) using
          cached model responses. Token counts and latency are as recorded in the run; cost is computed from those
          token counts at the list prices in config/agent.yaml, not taken from an invoice.
        </p>
      </section>
      {agent.decisions.map((a) => {
        const k = `c-d${String(a.day)}`;
        const dec = byDay.get(a.day);
        return (
          <section key={a.day} className="decision" aria-label={`Decision on day ${String(a.day)}`}>
            <h2>
              Day {a.day}
              <span className={a.source === "llm" ? "tag tag-prereg" : "tag tag-caveat"} data-testid={`${k}-source`}>
                {a.source === "llm" ? "LLM" : "fallback to A+"}
              </span>
              {dec && (
                <span className="small">
                  trigger:{" "}
                  <abbr title={`trigger code: ${dec.reason}`} data-testid={`${k}-trigger`}>{triggers[dec.reason] ?? dec.reason}</abbr>
                </span>
              )}
            </h2>
            <div className="grid2">
              <div>
                <p><b>Chosen plan</b> <code data-testid={`${k}-plan`}>{a.plan_id ?? DASH}</code></p>
                <p><b>Rationale</b> <span className="small">(the model's own words, unedited)</span>{" "}<span data-testid={`${k}-rationale`}>{a.rationale ?? DASH}</span></p>
                {a.evidence.length > 0 && <p className="small evidence-label">Evidence the model cited (plan ids)</p>}
                {a.evidence.length > 0 && <ul className="evidence">{a.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>}
                {a.fallback_reason && <p className="caveat"><b>Fallback reason</b> <span data-testid={`${k}-fallback`}>{a.fallback_reason}</span></p>}
                {dec && (
                  <p>
                    <b>Actions</b>{" "}
                    {dec.actions.length === 0 ? "none" : dec.actions.map((x, i) => (
                      <span key={i} className="kv">{i > 0 ? "; " : ""}<code>{actionText(x)}</code> ({dec.outcomes[i] ?? ""})</span>
                    ))}
                    ; world gate: <span data-testid={`${k}-gate`}>{dec.gate_accepted ? "accepted" : "rejected"}</span>
                  </p>
                )}
                <p><b>Model-call retries</b> <span data-testid={`${k}-retries`}>{count(a.retries)}</span></p>
                <p><b>Rollouts</b> <span data-testid={`${k}-rollouts`}>{a.rollout_budget === 0 ? "not applicable (B does not simulate)" : `${count(a.rollouts_used)} of ${count(a.rollout_budget)}`}</span></p>
              </div>
              <div>
                <p><b>Tool calls</b></p>
                <ol className="tools">
                  {a.tool_calls.map((t, j) => (
                    <li key={j} className={t.ok ? "" : "bad"} data-testid={`${k}-t${String(j)}`}>{toolText(t.name, t.ok, t.error_code, t.rollouts_charged)}</li>
                  ))}
                </ol>
              </div>
            </div>
            {dec && dec.candidates.length > 0 && (
              <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
                <caption>Candidate plans simulated (hypothetical futures on the planner's model; lower score is better)</caption>
                <thead><tr><th>plan</th><th>samples</th><th>mean score</th><th>p10</th><th>p90</th><th>status</th></tr></thead>
                <tbody>
                  {dec.candidates.map((c) => {
                    const ck = `${k}-${c.plan_id}`;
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
              </table></div>
            )}
            <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
              <caption>Model calls</caption>
              <thead><tr><th>stage</th><th>output</th><th>tokens</th><th>latency</th><th>cost</th></tr></thead>
              <tbody>
                {a.model_calls.map((m, j) => {
                  const mk = `${k}-m${String(j)}`;
                  return (
                    <tr key={j} className={m.valid ? "" : "bad"}>
                      <td data-testid={`${mk}-stage`}>{m.stage}</td>
                      <td data-testid={`${mk}-valid`}>{m.valid ? "valid" : `✗ rejected: ${m.error ?? "invalid"}`}</td>
                      <td data-testid={`${mk}-tokens`}>{tokens(m.input_tokens, m.output_tokens, m.cache_read_tokens)}</td>
                      <td data-testid={`${mk}-latency`}>{latency(m.latency_s, display.seconds_decimals)}</td>
                      <td data-testid={`${mk}-cost`}>{usd(m.cost_usd, ud + 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table></div>
            <details className="transcript">
              <summary>Transcript ({a.transcript.length} messages; the system prompt is shown once below)</summary>
              {a.transcript.map((m, i) => (
                <div key={i} className={`msg msg-${m.role}`}>
                  <div className="role">{m.role === "user" ? "to the model" : "model"}</div>
                  <pre tabIndex={0}>{m.content}</pre>
                </div>
              ))}
            </details>
          </section>
        );
      })}
      {agent.system_prompt && (
        <details className="transcript">
          <summary>System prompt ({agent.prompt_version})</summary>
          <pre tabIndex={0}>{agent.system_prompt}</pre>
        </details>
      )}
    </>
  );
}
