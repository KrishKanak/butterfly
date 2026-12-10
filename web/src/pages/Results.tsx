import type { ReactNode } from "react";
import { IntervalPlot, type IntervalRow } from "../components/IntervalPlot";
import type { Bundle, Comparison, Display, EpisodeIndex } from "../lib/data";
import { count, familyName, fixed, interval, musd, pct, signed, tid, usd, wtl } from "../lib/format";

/** A number with its data-testid (checked by e2e/results.spec.ts) and its source as a tooltip. */
function N({ id, src, children }: { id: string; src?: string | undefined; children: string }) {
  return (
    <span className="num" data-testid={id} title={src ? `source: ${src}` : undefined}>
      {children}
    </span>
  );
}

function Tag({ kind, children }: { kind: "prereg" | "secondary" | "descriptive" | "caveat"; children: ReactNode }) {
  return <span className={`tag tag-${kind}`}>{children}</span>;
}

const SECONDARY = "secondary, not pre-registered";

const VARIANTS: [string, string][] = [
  ["A", "fixed rule-based controller"],
  ["A+", "static rule: restriction level 3 always, emergency repair when unlocked and affordable"],
  ["B", "LLM with observations and forecasts, no simulation tool"],
  ["C", "non-LLM search: successive halving over the plan library, 100 rollouts per decision"],
  ["D", "LLM planning with counterfactual simulation, same 100-rollout budget"],
];

function diffText(c: Comparison, d: Display): string {
  return `${signed(c.mean_diff.v, d.diff_decimals)} ${interval(signed(c.ci_low.v, d.diff_decimals), signed(c.ci_high.v, d.diff_decimals))}`;
}

function CompCells({ prefix, c, d }: { prefix: string; c: Comparison; d: Display }) {
  return (
    <>
      <td><N id={tid(prefix, "n")} src={c.n.src}>{count(c.n.v)}</N></td>
      <td><N id={tid(prefix, "diff")} src={c.mean_diff.src}>{signed(c.mean_diff.v, d.diff_decimals)}</N></td>
      <td>
        <N id={tid(prefix, "ci")} src={c.ci_low.src}>
          {interval(signed(c.ci_low.v, d.diff_decimals), signed(c.ci_high.v, d.diff_decimals))}
        </N>
      </td>
      <td><N id={tid(prefix, "wtl")} src={c.wins.src}>{wtl(c.wins.v, c.ties.v, c.losses.v)}</N></td>
    </>
  );
}

function verdict(c: Comparison): string {
  return c.ci_low.v <= 0 && 0 <= c.ci_high.v
    ? "The 95% interval includes 0: no difference detected."
    : "The 95% interval excludes 0.";
}

const SEED_SET_TEXT: Record<string, string> = { test: "test seeds", confirmation: "confirmation seeds" };

export function Results({ bundle, index }: { bundle: Bundle; index: EpisodeIndex | null }) {
  const d = bundle.display;
  const p = bundle.primary;
  const families = Object.keys(p.per_family);
  const primaryArm = p.arm.v;
  const isSecondaryModel = (arm: string) => arm !== primaryArm && arm !== "-";
  const levelOrder = ["none", "moderate", "severe"].filter((lv) => lv === "moderate" || lv in bundle.levels);

  const familyRows: IntervalRow[] = Object.entries(p.per_family).map(([f, row]) => {
    const c = row.D_vs_C;
    return { key: f, label: familyName(f), diff: c.mean_diff.v, lo: c.ci_low.v, hi: c.ci_high.v, text: diffText(c, d) };
  });
  const overallRow: IntervalRow = {
    key: "all", label: "all families", diff: p.overall.mean_diff.v, lo: p.overall.ci_low.v, hi: p.overall.ci_high.v, text: diffText(p.overall, d),
  };

  return (
    <main className="results">
      <header className="page-head">
        <h1>Results</h1>
        <p className="lede intro">
          BUTTERFLY is an AI agent (an LLM) that runs a simulated city water system and, before each decision,
          tries its candidate plans out in simulated futures. This experiment tested whether that beats a plain
          computer search over the same plans with the same number of simulations.
        </p>
      </header>

      {/* ------------------------------------------------------------------ primary */}
      <section aria-labelledby="primary-h">
        <h2 id="primary-h">Primary result: D vs C <Tag kind="prereg">pre-registered</Tag></h2>
        <p>
          D is the LLM with simulation, C the plain search. A negative difference would mean D did better.
        </p>
        <div className="headline">
          <div className="hero">
            <span className="hero-label">D − C, all families</span>
            <N id="primary-diff" src={p.overall.mean_diff.src}>{signed(p.overall.mean_diff.v, d.diff_decimals)}</N>
            <N id="primary-ci" src={p.overall.ci_low.src}>
              {interval(signed(p.overall.ci_low.v, d.diff_decimals), signed(p.overall.ci_high.v, d.diff_decimals))}
            </N>
          </div>
          <div className="hero-side">
            <p className="verdict" data-testid="primary-verdict">{verdict(p.overall)}</p>
            <p>
              Pairs <N id="primary-n" src={p.overall.n.src}>{count(p.overall.n.v)}</N>; D better / tie / C better:{" "}
              <N id="primary-wtl" src={p.overall.wins.src}>{wtl(p.overall.wins.v, p.overall.ties.v, p.overall.losses.v)}</N>
            </p>
            {p.sensitivity_without_timed_out && p.sensitivity_without_timed_out.n.v === p.overall.n.v && (
              <p className="small" data-testid="primary-sens-note">
                No D episode timed out, so the pre-registered sensitivity analysis equals the primary.
              </p>
            )}
            {p.sensitivity_without_timed_out && p.sensitivity_without_timed_out.n.v !== p.overall.n.v && (
              <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
                <caption>Sensitivity: without pairs whose D episode timed out (pre-registered)</caption>
                <thead><tr><th>pairs</th><th>D − C</th><th>95% CI</th><th>D better / tie / C better</th></tr></thead>
                <tbody><tr><CompCells prefix="primary-sens" c={p.sensitivity_without_timed_out} d={d} /></tr></tbody>
              </table></div>
            )}
          </div>
        </div>
        <p className="meta">
          {primaryArm}, {p.mismatch.v} model mismatch, {SEED_SET_TEXT[p.seed_set.v] ?? p.seed_set.v}, paired by
          family and seed, 95% family-stratified bootstrap interval.
        </p>
        <p className="small">
          Scores are normalized by the fixed rule-based controller A: each score is divided by A's mean on the
          development seeds for the same family and mismatch level (A = 1.0; lower is better). Differences are
          first − second, so a negative difference means the first variant did better.
        </p>
        <details className="variants">
          <summary>Variants</summary>
          <ul>{VARIANTS.map(([v, text]) => <li key={v}><b>{v}</b>: {text}</li>)}</ul>
        </details>
        <IntervalPlot rows={[overallRow, ...familyRows]} title="D − C by family, with 95% intervals" axisLabel="D − C (A-normalized); left of 0 = D better" />
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <caption>Per family: reported alongside the pre-registered primary result; not separately tested</caption>
          <thead>
            <tr><th>family</th><th>pairs</th><th>D − C</th><th>95% CI</th><th>D better / tie / C better</th><th>D</th><th>C</th><th>A+</th></tr>
          </thead>
          <tbody>
            {Object.entries(p.per_family).map(([f, row]) => {
              return (
                <tr key={f}>
                  <th scope="row">{familyName(f)}</th>
                  <CompCells prefix={tid("primary", f)} c={row.D_vs_C} d={d} />
                  {(["D", "C", "A+"] as const).map((v) => (
                    <td key={v}>
                      {row.normalized_mean[v] && (
                        <N id={tid("primary", f, "norm", v)} src={row.normalized_mean[v].src}>{fixed(row.normalized_mean[v].v, d.norm_decimals)}</N>
                      )}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table></div>
        <p className="small">D, C and A+ columns: mean normalized score (A = 1.0; lower is better).</p>
      </section>

      {/* ------------------------------------------------------------------ confirmation */}
      <section aria-labelledby="confirm-h">
        <h2 id="confirm-h">Confirmation run: H1–H6 <Tag kind="prereg">pre-registered</Tag></h2>
        <p className="meta">
          Hypotheses from the exploratory analysis of the primary run, fixed before the run, tested on fresh{" "}
          {SEED_SET_TEXT[bundle.confirm.seed_set.v] ?? bundle.confirm.seed_set.v} at mismatch none and severe.
          One-sided bootstrap p-values, Holm–Bonferroni correction at α = <N id="confirm-alpha" src={bundle.confirm.alpha.src}>{String(bundle.confirm.alpha.v)}</N>.
        </p>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <thead>
            <tr><th>hypothesis</th><th>pairs</th><th>mean diff</th><th>95% CI</th><th>p (one-sided)</th><th>Holm p</th><th>first better / tie / second better</th><th>result</th></tr>
          </thead>
          <tbody>
            {bundle.confirm.hypotheses.map((h) => {
              const k = `h${String(h.number.v)}`;
              return (
                <tr key={k}>
                  <th scope="row"><span data-testid={tid(k, "label")}>{h.hypothesis.v}</span></th>
                  <td><N id={tid(k, "n")} src={h.pairs.src}>{count(h.pairs.v)}</N></td>
                  <td><N id={tid(k, "diff")} src={h.mean_diff.src}>{signed(h.mean_diff.v, d.diff_decimals)}</N></td>
                  <td><N id={tid(k, "ci")} src={h.ci_low.src}>{interval(signed(h.ci_low.v, d.diff_decimals), signed(h.ci_high.v, d.diff_decimals))}</N></td>
                  <td><N id={tid(k, "p")} src={h.p_one_sided.src}>{fixed(h.p_one_sided.v, d.p_decimals)}</N></td>
                  <td><N id={tid(k, "holm")} src={h.holm_adjusted_p.src}>{fixed(h.holm_adjusted_p.v, d.p_decimals)}</N></td>
                  <td><N id={tid(k, "wtl")} src={h.x_wins.src}>{wtl(h.x_wins.v, h.ties.v, h.x_losses.v)}</N></td>
                  <td>
                    <span className={h.supported.v ? "status ok" : "status no"} data-testid={tid(k, "verdict")}>
                      {h.supported.v ? "Supported" : "Not supported"}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
        <p className="small">
          "Not supported" means the data did not meet the pre-registered bar after correction; it is not evidence of
          no difference.
        </p>
        <h3>Mechanism checks</h3>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <thead><tr><th>check</th>{Object.keys(bundle.confirm.M1).map((lv) => <th key={lv}>mismatch {lv}</th>)}</tr></thead>
          <tbody>
            <tr>
              <th scope="row">M1 (drought): D − C mean spend, 95% CI; does D spend more?</th>
              {Object.entries(bundle.confirm.M1).map(([lv, m]) => (
                <td key={lv}>
                  <N id={tid("m1", lv, "diff")} src={m.mean_spend_diff_usd.src}>{musd(m.mean_spend_diff_usd.v, d.usd_decimals)}</N>{" "}
                  <N id={tid("m1", lv, "ci")} src={m.ci_low_usd.src}>{interval(musd(m.ci_low_usd.v, d.usd_decimals), musd(m.ci_high_usd.v, d.usd_decimals))}</N>;{" "}
                  <span data-testid={tid("m1", lv, "verdict")}>{m.d_spends_more.v ? "Yes" : "No"}</span>
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">M2 (demand surge): mean restriction level before the surge; ordered A+ &gt; C &gt; D?</th>
              {Object.entries(bundle.confirm.M2).map(([lv, m]) => (
                <td key={lv}>
                  {Object.entries(m.mean_restriction_before_surge).map(([v, x], i) => (
                    <span key={v} className="kv">{i > 0 && " · "}{v} <N id={tid("m2", lv, v)} src={x.src}>{fixed(x.v, d.norm_decimals)}</N></span>
                  ))}
                  ; <span data-testid={tid("m2", lv, "verdict")}>{m.order_aplus_gt_c_gt_d.v ? "Yes" : "No"}</span>
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row">
                M3 (all families): does C beat D in more than half of the non-tied pairs? Win counts and one-sided sign-test
                p-value <Tag kind="descriptive">mechanism check, descriptive</Tag>
              </th>
              {Object.entries(bundle.confirm.M3).map(([lv, m]) => (
                <td key={lv}>
                  <span data-testid={tid("m3", lv, "wins")}>{`C ${String(m.c_wins.v)} · D ${String(m.d_wins.v)} · ties ${String(m.ties.v)}`}</span>
                  ; p <N id={tid("m3", lv, "p")} src={m.p_one_sided.src}>{fixed(m.p_one_sided.v, d.p_decimals)}</N>
                </td>
              ))}
            </tr>
          </tbody>
        </table></div>
        <p className="small">
          M3 is a mechanism check: the pre-registration defines its test but no decision threshold, so only the counts
          and p-values are shown. It was motivated by the primary run, where C won most non-tied pairs; both the
          mismatch level and the seed set differ from that run.
        </p>
        <p className="small">
          D fallback decisions in the confirmation run:{" "}
          {Object.entries(bundle.confirm.d_fallback_decisions).map(([lv, n], i) => (
            <span key={lv}>{i > 0 && ", "}{lv} <N id={tid("confirm", lv, "d-fallbacks")} src={n.src}>{count(n.v)}</N></span>
          ))}
          .
        </p>
      </section>

      {/* ------------------------------------------------------------------ levels */}
      <section aria-labelledby="levels-h">
        <h2 id="levels-h">D vs C across model-mismatch levels</h2>
        <p className="caveat" role="note">
          <Tag kind="caveat">seed-set caveat</Tag> Moderate mismatch uses the test seeds (the primary run); none and
          severe use fresh confirmation seeds. Differences between levels mix the mismatch level with the seed set.
        </p>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <thead>
            <tr><th>mismatch</th><th>seeds</th><th>pairs</th><th>D − C</th><th>95% CI</th><th>D better / tie / C better</th><th>status</th></tr>
          </thead>
          <tbody>
            {levelOrder.map((lv) => {
              const block = lv === "moderate" ? { seed_set: p.seed_set, overall: p.overall } : bundle.levels[lv];
              if (!block) return null;
              return (
                <tr key={lv}>
                  <th scope="row">{lv}</th>
                  <td><span data-testid={tid("level", lv, "seeds")}>{SEED_SET_TEXT[block.seed_set.v] ?? block.seed_set.v}</span></td>
                  <CompCells prefix={tid("level", lv)} c={block.overall} d={d} />
                  <td>{lv === "moderate" ? <Tag kind="prereg">primary</Tag> : <Tag kind="secondary">{SECONDARY}</Tag>}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <caption>
            Mean normalized score by family and level (lower is better). Each level is normalized by A's own
            development-seed mean at that level, so this shows performance relative to A at each level, not absolute
            degradation. <Tag kind="caveat">seed-set caveat applies</Tag>
          </caption>
          <thead>
            <tr>
              <th>family</th>
              {levelOrder.map((lv) => <th key={lv} colSpan={3}>{lv}</th>)}
            </tr>
            <tr>
              <th />
              {levelOrder.flatMap((lv) => ["D", "C", "A+"].map((v) => <th key={lv + v}>{v}</th>))}
            </tr>
          </thead>
          <tbody>
            {families.map((f) => (
              <tr key={f}>
                <th scope="row">{familyName(f)}</th>
                {levelOrder.flatMap((lv) => {
                  const norm = lv === "moderate" ? p.per_family[f]?.normalized_mean : bundle.levels[lv]?.per_family[f]?.normalized_mean;
                  return ["D", "C", "A+"].map((v) => {
                    const leaf = norm?.[v];
                    return <td key={lv + v}>{leaf && <N id={tid("level", lv, f, "norm", v)} src={leaf.src}>{fixed(leaf.v, d.norm_decimals)}</N>}</td>;
                  });
                })}
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="small">None and severe rows apply the primary analysis method to the confirmation run: {SECONDARY}.</p>
      </section>

      {/* ------------------------------------------------------------------ secondary */}
      <section aria-labelledby="sec-h">
        <h2 id="sec-h">Secondary comparisons <Tag kind="secondary">{SECONDARY}</Tag></h2>
        <p className="meta">
          Moderate mismatch, test seeds, same method as the primary analysis; descriptive, no multiplicity
          correction. The smaller model ran on a subset of the test seeds.
        </p>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <thead>
            <tr><th>comparison</th><th>pairs</th><th>mean diff</th><th>95% CI</th><th>first better / tie / second better</th><th>notes</th></tr>
          </thead>
          <tbody>
            {bundle.secondary.comparisons.map((c) => {
              const k = tid("sec", c.id.v);
              const haiku = isSecondaryModel(c.x.arm.v) || isSecondaryModel(c.y.arm.v);
              const notes = (
                [
                  [c.x, c.x_fallback_decisions, c.x_decisions],
                  [c.y, c.y_fallback_decisions, c.y_decisions],
                ] as const
              ).flatMap(([side, fb, n]) =>
                isSecondaryModel(side.arm.v) && fb && n && n.v > 0
                  ? [`${side.arm.v} ${side.variant.v} fell back to the A+ rule on ${count(fb.v)} of ${count(n.v)} decisions (${pct(fb.v / n.v, d.pct_decimals)})`]
                  : [],
              );
              return (
                <tr key={k}>
                  <th scope="row">
                    {c.x.variant.v} ({c.x.arm.v}) − {c.y.variant.v} ({c.y.arm.v})
                    <div className="small">{c.question.v}</div>
                  </th>
                  <CompCells prefix={k} c={c.overall} d={d} />
                  <td>
                    <Tag kind="secondary">{SECONDARY}</Tag>
                    {haiku && notes.length > 0 && (
                      <div className="caveat-inline">
                        <Tag kind="caveat">fallback caveat</Tag>{" "}
                        <span data-testid={tid(k, "caveat")}>{notes.join("; ")}</span>
                      </div>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      </section>

      {/* ------------------------------------------------------------------ cost */}
      <section aria-labelledby="cost-h">
        <h2 id="cost-h">Cost, latency and fallbacks <Tag kind="descriptive">descriptive</Tag></h2>
        <p className="meta">
          Per episode, moderate mismatch, test seeds. Fallback = a decision where the A+ rule decided instead of the
          LLM: its output was still invalid after one retry, or it hit the per-decision LLM-call limit.
        </p>
        <p className="caveat" role="note">
          <Tag kind="caveat">fallback caveat</Tag> Rows marked with it are the smaller model; its D episodes fell back
          to the A+ rule on many more decisions than the primary model's (see the fallback column), so part of each
          of its scores reflects the A+ rule, not the model.
        </p>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <thead>
            <tr><th>model</th><th>variant</th><th>family</th><th>episodes</th><th>API cost</th><th>LLM calls</th><th>wall time (s)</th><th>fallback decisions</th><th>notes</th></tr>
          </thead>
          <tbody>
            {bundle.secondary.llm_rates.map((r) => {
              const k = ["rate", r.arm.v, r.variant.v, r.family.v] as const;
              return (
                <tr key={tid(...k)}>
                  <td className="nowrap">{r.arm.v}</td>
                  <td>{r.variant.v}</td>
                  <td>{familyName(r.family.v)}</td>
                  <td><N id={tid(...k, "episodes")} src={r.episodes.src}>{count(r.episodes.v)}</N></td>
                  <td><N id={tid(...k, "cost")} src={r.cost_usd_per_episode.src}>{usd(r.cost_usd_per_episode.v, d.usd_decimals + 2)}</N></td>
                  <td><N id={tid(...k, "calls")} src={r.calls_per_episode.src}>{fixed(r.calls_per_episode.v, d.seconds_decimals)}</N></td>
                  <td><N id={tid(...k, "wall")} src={r.wall_s_per_episode.src}>{fixed(r.wall_s_per_episode.v, d.seconds_decimals)}</N></td>
                  <td><N id={tid(...k, "fallback")} src={r.fallback_rate.src}>{pct(r.fallback_rate.v, d.pct_decimals)}</N></td>
                  <td>{isSecondaryModel(r.arm.v) && <Tag kind="caveat">fallback caveat</Tag>}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
        <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
          <caption>API spend by run</caption>
          <thead><tr><th>run</th><th>billed (confirmed)</th><th>unconfirmed (almost certainly not billed)</th></tr></thead>
          <tbody>
            {bundle.spend.map((s) => (
              <tr key={s.run_id.v}>
                <th scope="row">{s.run_id.v}</th>
                <td><N id={tid("spend", s.run_id.v, "billed")} src={s.billed_usd.from?.join(" − ")}>{usd(s.billed_usd.v, d.usd_decimals)}</N></td>
                <td><N id={tid("spend", s.run_id.v, "unconfirmed")} src={s.unconfirmed_usd.src}>{usd(s.unconfirmed_usd.v, d.usd_decimals)}</N></td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="small">
          Billed = the run ledger's total minus its unconfirmed spend: worst-case reservations for calls whose bill
          was never confirmed (during a network outage in grid-v04).
        </p>
      </section>

      {/* ------------------------------------------------------------------ worlds */}
      <section aria-labelledby="worlds-h">
        <h2 id="worlds-h">Exported worlds, including failure examples</h2>
        {index && index.episodes.length > 0 ? (
          <>
            <p className="meta">
              Chosen by a fixed rule in code, from the raw-score difference D − C of each pair: per family, the
              median seed (the lower median for an even count; ties broken by seed), D's largest loss to C (the
              failure example) and D's largest win over C. Each world has A, A+, B, C and D replays; the replay
              pages come next.
            </p>
            <div className="scroll-x" tabIndex={0} role="group" aria-label="Table; scrolls sideways if it does not fit"><table>
              <thead><tr><th>family</th><th>median</th><th>largest loss (failure example)</th><th>largest win</th></tr></thead>
              <tbody>
                {[...new Set(index.episodes.map((e) => e.family))].map((f) => (
                  <tr key={f}>
                    <th scope="row">{familyName(f)}</th>
                    {["median", "largest_loss", "largest_win"].map((role) => {
                      const e = index.episodes.find((x) => x.family === f && x.roles.includes(role));
                      return <td key={role}>{e && <span data-testid={tid("world", f, role)}>{`seed ${String(e.seed)}`}</span>}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table></div>
          </>
        ) : (
          <p data-testid="worlds-empty">No episodes exported.</p>
        )}
      </section>
    </main>
  );
}
