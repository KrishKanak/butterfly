# BUTTERFLY — Counterfactual Intelligence Engine

> What if an AI agent could test possible futures before making a decision?

**Status:** Project specification · v0.4.2 (supersedes v0.4.1)
**Scope of this version:** v1 = a complete, evaluated, publicly demoable system. Anything marked **v2** is a stretch goal and must not start until v1 is finished.

---

## 0. Changelog

### v0.6 (Phase 6 scope: write-up; approved by the project owner)

Write-up only. No change to the engine, objective, prompts, analyses or any result.

| Change | Reason | Where |
|---|---|---|
| **Working hook reworded**: simulation helped the LLM a lot (D vs B), did not beat plain search (D ≈ C), and a static rule beat both on demand surges | The old hook implied D beat search; the pre-registered result is that it did not | §15 |
| **Report generated from a template** (`docs/report.template.md` → `docs/report.md` by `python -m replay.report`): every number is a placeholder resolved from a result or config file; rendering fails on any typed number | "Every claim traces to a result file" (§13 Phase 6) enforced in code, not by review | §13 |
| **Release plan**: repository made public with an MIT licence and the replay site published on GitHub Pages, after a full-history secret scan and a check that no results, response cache or `.env` was ever committed | Owner decision | §13 |

### v0.5 (Phase 5 scope: site pages; approved by the project owner)

Site scope only. No change to the engine, objective, weights, prompts, analyses, `decision_config_hash` or any result.

| Change | Reason | Where |
|---|---|---|
| **Animated 2D city view and planner race added as v1 site items**: replays of exported episodes only (A+, B, C and D on the same world, shared day scrubber; B added by the owner during Phase 5), no live simulation | Owner decision; cheap because both reuse the exports and the World page | §10, §13 |
| **Live what-if mode recorded as a v2 extension** (simulator in the browser via Pyodide); v1 stays replay-only | Owner decision after a feasibility check (measurements in §13 v2) | §10, §13 |
| **Phase 5 page order:** Results, Agent console, World, Timeline explorer, city view and race, polish | Owner decision: a usable site before the fan charts | §13 |

### v0.4.2 (Phase 4 scope: confirmatory run, budget sweep dropped; approved by the project owner)

The budget sweep was dropped **before any budget-sweep episode on test seeds**, from rollout-usage counts only (no score consulted). The confirmatory run (§9.1b) is registered and tagged `prereg-v04.2` **before any episode at mismatch none or severe**. No change to the objective, weights, prompts, the primary analysis, `decision_config_hash` or any replay result.

| Change | Reason | Where |
|---|---|---|
| **Pre-registered confirmatory run at mismatch none and severe** (§9.1b): hypotheses H1–H6 from the exploratory analysis of run A, Holm–Bonferroni at α = 0.05, mechanism checks M1–M3, analysis code `experiments/confirm.py`; committed and tagged `prereg-v04.2` before any none or severe episode | Owner decision after run A, run B and the exploratory analysis | §9.1b |
| **Confirmation seeds 2000–2029** (`seeds.confirm_first`, `confirm_per_family`), never used before; behind the same opt-in as test seeds; `--seeds confirm:0-29` | Independent worlds: test-seed worlds are identical across mismatch levels and suggested the hypotheses | §9.1b, §9.4 |
| **Mismatch none and severe run on confirmation seeds without B**, instead of on test seeds with B and D | Owner decision (cost; B vs D answered at moderate) | §9.4 |
| **Budget sweep dropped.** The question whether fewer simulated futures hurt D stays open and moves to v2 | In the primary run (`grid-v04`, budget 100) D used a mean of 49.0 rollouts per decision and never more than 60 (1,660 decisions), so a larger budget cannot change what D does; C cannot run below 60 rollouts per decision, so the lower budgets have no matched C comparison | §2, §9.4, §13 |

### v0.4.1 (transport-only amendment during run A; approved by the project owner)

Made **before any primary result was analysed**: run A (`grid-v04`) stopped at the cost cap after 440 of 480 episodes; no analysis was run and no D or C score was looked at. Lines already written record `git_commit` of tag `prereg-v04`; lines written after this amendment record tag `prereg-v04.1`. No change to the objective, weights, prompts, the experiment grid, the primary analysis statistics or `decision_config_hash`; whole-episode replay fingerprints are identical.

| Change | Reason | Where |
|---|---|---|
| **Transport-failure stop rule:** a call whose every attempt is a timeout, a lost connection or HTTP 429 (in any mix) stops the run (resumable) instead of falling back to A+ | A local network outage during run A failed every call of 4 drought D episodes (seeds 1016–1019) after a 45 s timeout (later attempts failed in ≤ 25 ms), causing 28 A+ fallbacks; the worst-case reservations of the failed attempts ($12.56 unconfirmed, almost certainly unbilled) also stopped the run at the cost cap | §8.4 |
| **D episodes with fallbacks caused by any backend error (transport failure or HTTP 5xx/408/409) are re-run, not kept;** decided from fallback reasons only, without looking at their scores. The 4 grid-v04 drought episodes (seeds 1016–1019) are moved to `results/experiments/grid-v04/archived_transport_fallbacks.jsonl` and re-run on resume; no other line in `episodes.jsonl` had a backend-error fallback (checked by reason only) | Owner decision: transport and server failures must not contaminate D episodes | §9.1 |
| **Analysis lists every `git_commit` in its input files** (line and dirty-line counts), in the JSON and the printed report; **it reads only `episodes.jsonl` files** and refuses archives and backups | The run spans two tagged commits; the run directory now holds an archive and a backup | §9.1 |

### v0.4 (Phase 4: harness, pre-registered analysis, request handling; approved by the project owner)

Committed **before any held-out test seed is used.** No change to the objective, weights, prompts (`3b-3`), the experiment grid or any replay result: whole-episode fingerprints (A, A+, C, mock B/D; four families, dev seeds 0–1) are identical before and after (the new per-call fields `attempts` and `unconfirmed_usd` excluded), and all 16 pilot-3b3 episodes still replay exactly from the cache.

| Change | Reason | Where |
|---|---|---|
| **Primary analysis made exact:** pairing by (family, seed); A-normalization per family and mismatch level; family-stratified percentile bootstrap (10,000 resamples, fixed seed `20261205`, 95%); ties = exactly equal raw scores; per-family normalized **and raw** results with A+ alongside; sensitivity analysis without timed-out pairs | Owner decision (pre-registration) | §9.1 |
| **Episode time limit** (`harness.episode_timeout_s`, 600 s wall time per LLM episode): past it the planner uses A+ for the current and every later decision; the episode is finished, scored, flagged `timed_out` (with the day), kept in the primary analysis and reported | Owner decision: timed-out episodes are logged and reported, never dropped | §9.1, §9.5 |
| **Explicit request attempts:** the SDK's own retries are off (`max_retries=0`); the client retries itself and logs **every attempt** (outcome, latency, HTTP status, request id, wait, retry-after) in the decision record and as span events. **Request timeout 45 s** (was 120 s; pilot p95 2.8 s, p99 7.2 s), 2 retries | Owner request; the 186 s outlier (v0.3.3) was most likely a silent 120 s timeout plus SDK retry | §8.4 |
| **Stop rules for billing, credential and rate-limit errors:** HTTP 400–403 and `billing_error` / `authentication_error` / `permission_error` responses stop the run on the first attempt, whatever `x-should-retry` says; a call that gets HTTP 429 on every attempt stops the run instead of falling back to A+. Resumable. No change to the decision config hash or replay fingerprints | Owner decision: running out of credit, or transport-caused fallbacks, must not contaminate D episodes | §8.4 |
| **Two config hashes:** `decision_config_hash` (everything that can change a decision) and `agent_config_hash` (the full config). Replays and comparisons check the decision hash; runs recorded before v0.4 are checked by their legacy full hash, rebuilt with the old transport settings | Owner decision: transport settings must not invalidate replays | §8.4 |
| **Unconfirmed spend:** an attempt that times out or loses its connection may still be billed; its worst-case cost stays in the cost meter as unconfirmed spend (counted against the cap, reported separately). HTTP error responses are assumed unbilled | Conservative cost cap | §9.5 |
| **Experiment harness** (`experiments/`): episodes run in parallel threads with one shared, thread-safe client, response cache and cost meter; append-only results per run ID, resumable; spend ledger across resumes; test seeds refused without `--allow-test-seeds`; estimates from measured episodes | §13 Phase 4 | §9.5, §9.6 |
| **C needs ≥ 60 rollouts per decision** (successive halving gives each of the 60 library plans one rollout); the harness refuses C below that. **Resolved (v0.4.2): moot, the budget sweep is dropped** | Finding (Phase 4 smoke run) | §9.4 |
| **Mock LLM scales its screen to the remaining rollout budget** (unchanged at 100) | The budget sweep needs a mock D that runs at 25 | §8.4 |
| **CI evals** on a committed fixture of cached dev-seed responses (2 Sonnet episodes, 41 responses, no prompt text; gitleaks-clean) and a GitHub Actions workflow (ruff, pyright, pytest, evals, gitleaks) | §13 Phase 4 acceptance | §13 |

### v0.3.3 (Phase 3c: MCP server, parity test, tracing; approved by the project owner)

No change to the objective, weights, primary analysis, experiment grid, prompts (version `3b-3`) or any replay result: whole-episode fingerprints (A, A+, C, mock B/D; four families, dev seeds 0–1) are byte-identical before and after.

| Change | Reason | Where |
|---|---|---|
| **Step-by-step world loop** (`EpisodeStepper`: `next_decision` / `apply` / `result`); `run_episode` is a thin loop over it with the same policy call order | An MCP client drives the tools itself, so the world must wait between calls; both paths now share one loop | §4, §8.3 |
| **One decision-context builder** (`agents/context.py`: `DecisionMemory`, `registry_spec`) used by the in-process planner and the MCP session | Both build each decision's registry, shared forecast samples, budget and history identically | §8.1, §8.3 |
| **MCP session semantics.** The server plays one episode (Variant D tool set and limits). An accepted `propose_commit` ends the decision: the plan goes to the world gate, the world runs to the next replan point. **World gate rejects:** the decision is used up, nothing is applied, the day runs; the verdict appears in `get_history` (as in-process). **Rollout budget runs out:** `simulate_plan` returns `budget_exhausted`, nothing charged; the baseline and simulated plans stay committable. **Registry refuses a commit** (e.g. an unsimulated plan, or invalid input): as in-process, where a refused commit is an invalid LLM output retried `llm.max_retries` (1) times, one refused `propose_commit` per decision is allowed and the second applies the A+ fallback (`fallback_reason` "propose_commit rejected more often than the retry allowance"). **No commit:** the call that returns `call_limit` (30 calls per decision, as in-process) applies the A+ fallback (`source: fallback`); a client that stops calling leaves the world paused and, if the session closes, the episode is logged `incomplete`. **Logging difference (accepted):** when the call limit is hit, the in-process decision record can list further `call_limit` tool calls before its fallback (the planner's staged loop keeps asking), while the MCP session closes the decision at the first one; the applied actions and the world are identical. **After day 90** every call returns the new error code `episode_over`. Tool outputs are the registry's full-precision models, unchanged | Owner decision; the MCP session must behave exactly like the in-process planner | §8.3 |
| **Dev seeds only** over MCP: the family, seed and mismatch level are chosen on the server command line and never sent to the client; held-out test seeds are refused | Test seeds are reserved for Phase 4 | §8.3, §9.1 |
| **stdio only** for v1 (no Streamable HTTP) | Owner decision: no network surface without an acceptance check that needs it | §8.3, §11 |
| **Parity test** at two layers: a session called directly vs its twin over the SDK's in-memory MCP client (every tool and error, budget exhaustion, call-limit fallback, a forced world-gate rejection, one and two refused commits, the whole episode, Hypothesis-generated sequences), and the in-process D planner's recorded calls replayed over MCP (including a model whose commits are refused twice) (identical outputs, decisions and world). Plus a real-stdio subprocess test | Acceptance check (§13 Phase 3) | §8.3 |
| **Tracing** (OpenTelemetry API in code; SDK in the `telemetry` extra): one trace per decision (`invoke_agent butterfly-planner-{variant}`), spans `chat {model}` per LLM call (tokens, finish reason, validity), `execute_tool {tool}` per registry call (in-process and MCP), and `decision_gate` with the world verdict. Exported as JSON lines. **Spans carry no prompt or reply text** and no family, seed, config hash or true parameter; episodes are linked by an opaque id. The MCP SDK's own request spans are exported too when the server runs with `--trace`. OTLP export to a viewer is not wired in v1 (JSONL only) | §8.5; the no-hidden-state rule extends to traces | §8.5 |
| **Leakage test extended** to everything an MCP client receives (tool results, tool list, server info, instructions) and to every span, span event and resource attribute (no family words, seed, config hash, distinctive true parameters, or prompt/reply text) | Owner request | §6.5, §8.3, §8.5 |
| **New dependencies:** `mcp` (official MCP Python SDK, ≥ 2.3, < 3; `mcp` extra), `opentelemetry-api` (core), `opentelemetry-sdk` (`telemetry` extra); all three in `dev` | Listed in §11 | §11 |
| **Finding, prompt rounding (3b-3):** a cached replay of the 16 pilot-3b3 episodes (1,010 tool outputs shown to the LLM) found no significance, affordability, storage-threshold or hazard flips at 4 significant digits; 11 ties in compare_plans score columns at 5 decisions, all between values ≤ 5e-5 points apart, with rank and `diff_vs_best` still showing the order. Storage ≥ 10,000 ML never occurred in these states | Handoff check (`scripts/check_prompt_rounding.py`) | §8.2 |
| **Finding, runtime outlier:** the 186 s Sonnet D demand_surge pilot episode spent 184.7 s in API latency, 122.6 s of it in one `DChoice` call on day 67 (117 output tokens, valid); local compute was 0.5 s. The slow call is consistent with a 120 s request timeout followed by an SDK retry, which the records cannot confirm | Handoff check (`scripts/replay_hosted.py`); relevant to the Phase 4 per-episode timeout | §9.5 |

### v0.3.2 (Phase 3b: hosted model as the primary LLM; approved by the project owner)

The primary comparison (§9.1: D vs C, moderate mismatch, all four families, held-out test seeds, 100-rollout budget, paired by seed) is **unchanged except for the model**: D now runs on a hosted Claude model instead of a local model. **Primary model to be fixed after the pilot, before any test-seed run**; fixed after the pilot: **`claude-sonnet-5-5` with thinking off** (dev-seed validity and fallback rate; see the row below).

| Change | Reason | Where |
|---|---|---|
| **Hosted models: `claude-sonnet-5-5`** (provisional primary), **`claude-opus-5-5`** and **`claude-haiku-5-5`** (Anthropic API), all in the probe and the pilot. **Primary model to be fixed after the pilot, before any test-seed run.** Haiku is a secondary arm (B and D, moderate mismatch). A local open-weights model is optional and later | Owner decision: a paid hosted API as the main model; Opus added as a third candidate | §2, §8.4, §9.1, §9.4 |
| **Opus 5.5 always thinks:** it rejects both thinking-off forms, so it runs adaptive thinking (effort `medium`) with the larger thinking-plus-reply token budget; its thinking content is never stored, logged or shown, only on/off and token count. Its B/D results are therefore not thinking-off results like Sonnet's and Haiku's | API constraint | §8.4 |
| **New dependency: the official `anthropic` Python SDK** (≥ 2.17, < 3), in an optional `hosted` extra and in `dev` (the client's fake-transport tests build a real SDK client). Replaces the "OpenAI-compatible client" in §8.4 and §11 | Official client for the chosen API; no OpenAI-compatible shim | §8.4, §11 |
| **Structured outputs** (`output_config.format`, JSON schema) make every reply schema-valid; forced tool use is not available on Claude Sonnet 5.5. The planner still validates every reply in code. Plan `restriction` is an enum (0–3) so the API enforces it | Reliable JSON on both models | §8.2, §8.4 |
| **No temperature.** Claude Sonnet 5.5 and Haiku 5.5 reject non-default sampling parameters, so none is sent; hosted replies are not deterministic, and replay relies on the response cache | Owner asked for temperature 0, which the API does not accept on these models | §8.4 |
| **Thinking off by default** (Sonnet 5.5: `between_tools`; Haiku 5.5: `disabled`); effort set explicitly in config (`medium`). If thinking is ever enabled, thinking content is never stored, logged or shown: only that it was on and its token count | Cost, latency and the no-private-reasoning rule | §8.2, §8.4 |
| **No refusal fallback model.** A refusal is an invalid output (one retry, then A+), recorded with its stop reason | A silent model switch would contaminate the model comparison | §8.2 |
| **Prompt layout for caching** (prompt version `3b-1`): one static system message per variant (instructions, units, a glossary of tool-output fields, reply schemas) with a cache breakpoint; the changing content follows. D's propose and choose calls also cache the conversation so far | Prompt-cache reuse within and across decisions | §8.2, §8.4 |
| **Cost controls:** prices live in config with their source and date; every billed call is priced from the API's real token counts (input, cache writes, cache reads, output, thinking); every hosted run prints a token and cost estimate first and needs explicit confirmation; a **hard cost cap per run ID** (default $5, across resumes) stops the run cleanly before any call that could cross it; runs are resumable and earlier calls replay from the response cache at no cost. Result files record model (requested and served), SDK and API versions, prices, real tokens and cost | Spend must be bounded and traceable | §9.5 |
| **Phase 3 runtime gate also measures cost:** dollars per episode next to calls per episode and seconds per call | Cost, not only runtime, now decides the grid's feasibility | §13 |
| **Runaway guards (prompt version `3b-2`), approved after the probe:** per-step reply token limits (thinking off: propose 1,024; choose, final commit and B commit 512), plus a 2,048-token thinking allowance when thinking is on (so Opus propose = 3,072); `rationale` is the last field of every reply schema and is limited to 300 characters ("one or two sentences, under 300 characters"); schema field order is no longer sorted. A reply cut off at the limit or with a longer rationale is a **runaway**: invalid, one retry with a "reply was too long" note, then A+. Runaways are counted per call and reported per arm and step | Probe: replies ran away inside `rationale` to the token limit (Opus 2/2, Sonnet 1/2 choose calls); the API does not enforce `maxLength` | §8.2, §8.4 |
| **Conversation cache breakpoint off** (`cache_conversation: false`); the static system block keeps its breakpoint | Probe: cached prefixes do not carry across reply schemas, so the conversation write (1.25× input price) was never read | §8.4 |
| **Primary configuration fixed: `claude-sonnet-5-5`, thinking off** (effort medium). Pilot (results/hosted/pilot-3b): 100% valid, 0 runaways, 0 retries, 0 fallbacks over 24 episodes' worth of calls; Sonnet adaptive thinking: 4 runaways on B, ~134 thinking tokens per B episode and none on D, otherwise the same cost and behaviour. Haiku stays the secondary arm; Opus out of experiments for now | Owner decision after the pilot | §9.1 |
| **Pilot arms:** Haiku (thinking off), Sonnet (thinking off), Sonnet (adaptive thinking); B and D, 4 families, dev seed 0, moderate mismatch; one $20 cap for the run. **Opus 5.5 stays in config but out of the pilot and experiments for now** (estimated ~$18 for its 8 pilot episodes) | Owner decision | §9.5 |
| **Compact prompts (prompt version `3b-3`):** tool outputs shown to the LLM have floats rounded to 4 significant digits (`llm.prompt_significant_digits`), lists of records as column tables (`{"columns", "rows"}`, cells keep nulls), and null fields omitted outside tables; the system block keeps the field glossary and all 12 forecast weeks but no longer repeats the reply schemas (each request carries its schema as the structured-output format). Tool outputs themselves (registry, MCP) are unchanged: only the prompt rendering is compact | Probe on dev seed 0: mean prompt 7,463 → 4,616 tokens; Sonnet $/call 0.0148 → 0.0080; 100% valid on Sonnet and Haiku | §8.2, §8.4 |
| **Pilot finding (not a bug), pipe_failure dev seed 0:** Sonnet D held restriction 0 and started the emergency repair at the failure replan (day 22: offered, proposed, ranked first, committed), but lost ~104 ML of essential demand over days 21–35, while C had ordered a 300 ML import on day 14 that bypasses the damaged network. The planning model reconstructs an observed failure from the midpoints of the public hazard ranges (capacity × 0.475, leakage + 0.13; true values this episode 0.431 and + 0.175, plus a lower believed base leakage), which leaves believed net delivery (48.3 ML/day) just above essential demand (47.6) while the true value is 39.1; so every simulated plan showed zero essential shortfall and imports looked like pure cost. This is the designed model mismatch (§6.3). Possible later improvement (not adopted; it would change C, C* and D alike): estimate failure severity from the observed post-failure delivery | Recorded for interpretation of Phase 4 results | §6.3 |
| **Not built: local model client (Ollama).** Postponed; may return as an optional small local comparison | Owner decision | §8.4, §11 |

### v0.3.1 (Phase 3a: tools, planner loop, decision gate; approved by the project owner)

The primary analysis (§9.1) is **unchanged**. D's plans are restricted to Variant C's plan library, so D vs C compares decision-making in one plan space.

| Change | Reason | Where |
|---|---|---|
| **Fallback is Variant A+** (static rule, zero rollouts) instead of "the Variant C choice". Fallback rate reported per variant and per family | Falling back to C would blur the D vs C comparison and give B simulation through the fallback | §8.2, §9.3 |
| **Staged loop** for the experiments: code calls the tools, the LLM only chooses. Free-form tool calling is deferred to the MCP server (Phase 3c) and is not part of the experiments | Reliable with small local models; fixed calls per decision; one registry keeps MCP parity | §8.2 |
| **D allocates its rollout budget:** each proposed plan carries `n_samples` (1–10); code checks the total fits the 100-rollout budget; the no-change baseline gets the smallest `n_samples` the LLM gave (minimum 1) | Gives the LLM a real decision (screen many plans cheaply or test few carefully) under the same budget as C | §8.1, §8.2 |
| `simulate_plan(plan, n_samples)`: no `horizon` argument (fixed to the rest of the episode, §5); samples are the decision's shared forecast samples, first n | The horizon is locked, and common random numbers with C require the shared samples | §8.1 |
| `compare_plans(plan_ids)` takes plan ids simulated in this decision (not branch ids) and ranks a subset on the samples that subset shares; after a revision the table is a head-to-head of the revised plans. Rows show the paired difference to the best plan ± standard error, the bad-tail score and essential shortfall | Branches are per sample, too fine-grained for the LLM. Ranking unequal sample sets by their own means was biased (found in the Phase 3a smoke transcript) | §8.1 |
| `get_history` reports the world gate's verdict and reason for each past decision (policies may observe verdicts; reasons name only observable quantities) | The planner's own pre-check is not what happened | §8.1 |
| **Decision gate in `simulation/gate.py`** (not `agents/decision_gate.py`); the world loop calls it for every variant. A decision is accepted or rejected **as a whole** | `simulation/` may not import `agents/`, and every variant's actions must take the one gated path. Atomic decisions make LLM retries clean; A, A+ and C results are unchanged (regression test) | §4, §12 |
| Clearly infeasible plans (unaffordable, repair not available, import over cap) are rejected at validation, before any rollouts, with the reason shown to the LLM | No rollouts wasted on plans the gate would refuse | §8.2 |
| Tool outputs carry units (ML, $, days) in field names and descriptions, and never name the scenario family, a seed or the config hash (tested) | The LLM must read quantities correctly and must not learn hidden labels | §8.1 |
| **Fixed-plan reference under atomic decisions:** the Phase 2 gate's fixed open-loop candidates re-issue their whole decision each time; when the re-ordered import breaks the delivery cap the gate now rejects the whole decision (restriction and repair included), where the old loop skipped only the import. Rerun with base A+: every reported per-family result, the selected fixed plan (`r3\|emergency_main\|-`, same score) and the pass status are identical; 23 of 60 non-selected candidate selection scores change. The rerun (`results/gate_v03d_aplus_recheck.json`) is the new reference | One gated path to the world for every policy, including diagnostics | §12, Phase 2 gate |
| **Not built, noted for later:** richer conditional plans (e.g. "import if storage < 30%") as an optional exploratory variant outside the primary analysis | C's library cannot express them, so they cannot enter the D vs C comparison | §9.3 |

### v0.3 (Phase 2 decision-relevance gate; approved by the project owner)

The primary analysis (§9.1: D vs C, moderate mismatch, all families, held-out test seeds) is **unchanged**.

| Change | Reason | Where |
|---|---|---|
| **Shrinking planning horizon:** rollouts run to the end of the episode (remaining days, at most 90) instead of 30 days | A 30-day horizon gave water left at the horizon no value, so search always deferred action on day 0 and plans never differed across families | §3, §5 |
| **Terminal reserve term** in the objective: penalty on `max(0, 0.25·C − S_end)`, scaled by `0.25·C`, weight 0.10; other weights × 0.9 | Stops plans and policies draining the reservoir at the end of the episode; the same objective scores plans and episodes | §9.2 |
| **Normalization:** each term divided by a fixed physical scale; the total is then divided by Variant A's dev-seed mean total per family | Per-term division by A's means (with floors) distorted trade-offs whenever A had little of a term | §9.2 |
| **Public forecast hazard model:** forecasts may sample a pipe failure and a demand surge from one hazard model shared by all families | Lets planning value pre-emptive action without the family label leaking that an event is certain | §6.6 |
| **Persistent demand anomaly** in forecasts (forecast-only tunable; decay **0.95/day**, chosen by minimizing the 7-day-ahead MAE of the demand index on dev seeds under Variant A, grid 0.70–0.99) | An observed surge was forgotten within days at the world's φ = 0.7 | §6.6 |
| **Restriction curtailment** counts in the discretionary term: each ML of discretionary demand removed by restrictions counts as 0.5 ML of discretionary shortfall (`restriction_curtailment_weight`); unplanned shortfall stays at 1.0 | Restrictions were nearly free (only the satisfaction term, weight 0.045, saw them), so search chose the maximum restriction almost everywhere | §9.2 |
| **Essential scale** shrunk to 10% of 90-day essential demand | With the full 90-day scale, $1M of spending scored the same as ~190 ML of essential shortfall, so search traded essential water for money | §9.2 |
| **Observation noise** on metered deliveries (σ 0.07) and observed inflow (σ 0.03), separate OBSERVATION seed stream | Exact observations reveal true leakage on day one, defeating model mismatch | §6.3 |
| **Import delivery modes:** reservoir (default) or direct-to-district with a daily cap; per-family override | Network-capacity failures make reservoir imports undeliverable | §6.2 |
| **Continuous gate target:** C* must cut mean essential shortfall by ≥ 70% vs no-change (binary rate still reported) | A binary "no shortfall" test failed even when C* removed ~95% of an unavoidable shortfall | §13 |
| **Distinct plans measured over all decisions**, plus a **fixed-policy check**: one family-blind plan, re-issued at every decision and selected on dev seeds 0–4 (best mean A-normalized score across all families), must score ≥ 10% worse than C* on dev seeds 5–9 in at least 3 of 4 families | The forecaster is family-blind, so day-0 choices legitimately coincide; the check tests that adaptive search beats the best static rule, without giving the static rule family knowledge or in-sample selection | §13 |
| **Phase 2 gate outcome (owner decision):** gate passed on decision relevance. Finding recorded, not a blocker: *a family-blind static rule (r3 + emergency repair on failure) outperforms C\* out of sample; search over the plan library overspends on repairs/imports under the 90-day objective.* The fixed-policy check is reported but no longer gates | Decision relevance is established; the static-rule result is itself evidence to report | §13, §9.7 |
| **New baseline A+** = that static rule, implemented as a policy; reported alongside every comparison; default rollout base policy | The rollout algorithm improves on its base policy, so the base should be the strongest known static policy | §7, §9.3 |
| **Limitation recorded:** repairs charged in full against 90 days of benefit; amortized capital cost listed as v2 | Likely undervalues repairs | §9.7, §13 |
| **Rollout-algorithm evaluation:** candidate plan for the first replan interval, then a reactive base policy (Variant A's rules by default; `hold_plan` as a diagnostic) | Open-loop plans could not react to sampled failures inside rollouts, which overvalued up-front spending on insurance | §7 |
| Scenario retune `retune_v1` (drought/surge storage and inflow lowered; failure `q_max_factor` 0.40–0.55; district imports for pipe_failure and combined) | No-change must fail in most seeds for decisions to matter | `config/scenarios.yaml` |

### v0.2 (from v0.1)

| Change | Reason |
|---|---|
| Locked episode length, replan cadence, objective weights and primary hypothesis | Removes open decisions that block Phase 1 and prevents post-hoc metric shopping |
| Added **model mismatch** (the agent's planning model is wrong in controlled ways) | Without it the problem is near-perfect-model planning and the result is predictable |
| Added a **decision-relevance check** to Phase 1–2 | If one plan always wins, every variant ties and the study is uninformative |
| Simulator tools exposed through an **MCP server** | Industry-standard agent–tool interface; any MCP client can drive the city |
| **Multi-model comparison** (small local model vs hosted frontier model) | Real ML evaluation; local model keeps experiments affordable |
| **OpenTelemetry tracing** using GenAI semantic conventions | Standard agent observability; powers the Agent Console |
| **Evals in CI** on cached LLM responses | Regression-tests the agent the way production teams do |
| 3D city, persistent memory (Variant E) moved to **v2** | Highest time cost, lowest evidence value for v1 |
| Explicit LLM call/runtime budget | Experiments are the real bottleneck, not code |

---

## 1. Project overview

BUTTERFLY is an agentic AI system in which an LLM planning agent manages a simulated city water system. When a crisis develops, the agent can snapshot the current world, propose candidate interventions, simulate them across many plausible futures in isolated branches, compare outcomes and commit one validated action to the authoritative world.

The alternate timelines are computational simulations, not predictions of real events. The agent has partial information, a finite simulation budget, imperfect forecasts and an imperfect model of the world. Its objective is robust decisions under uncertainty, not picking the most optimistic future.

The public experience is a replay website where visitors watch a crisis unfold, inspect the branching futures the agent considered, and see the evidence behind each decision. The simulator is also exposed as an MCP server, so any MCP-compatible assistant can observe the city, run counterfactuals and propose actions.

## 2. Research questions

**Primary (pre-registered, see §9.1):**
Under a matched rollout budget and moderate model mismatch, does an LLM planner with counterfactual simulation (Variant D) achieve a better objective score than a non-LLM search over the same action space (Variant C)?

**Secondary:**
1. Does simulation access improve an LLM planner over the same LLM without it (D vs B)?
2. Does a smaller, cheaper model with simulation (Claude Haiku 5.5, D) match or beat the primary model without simulation (Claude Sonnet 5.5, B)? (v0.3.2; a small local model is an optional later comparison.)
3. How does performance degrade as model mismatch grows (none → moderate → severe), and which variants degrade most gracefully?
4. Does exploring more futures (rollout budget sweep) justify the extra computation? (v0.4.2: answered descriptively, not by a sweep: at budget 100, D used at most 60 rollouts per decision, so more budget was never binding. Whether fewer futures hurt D is not tested in v1; see §13 v2.)

**Positioning.** Simulation-based planning, model predictive control, digital twins and counterfactual reasoning are established ideas. The contribution is a reproducible, interactive integration of them with a modern LLM agent stack and a controlled, honest evaluation. Do not claim the concept is new.

**A negative result is a valid result.** The LLM may not beat plain search, and simulation may hurt under severe mismatch. Both outcomes are reported with equal prominence.

## 3. Example scenario: city water crisis

A city has a falling reservoir, rising demand and a leaking distribution network. The agent observes stored water, a probabilistic rainfall forecast, district demand, repair options and the municipal budget.

Illustrative candidate plans:

| Plan | Intervention | Likely trade-off |
|---|---|---|
| A | Level-2 water restrictions | Lower demand, lower satisfaction |
| B | Emergency water imports | Immediate relief, high cost |
| C | Repair main leaks + level-1 restrictions | Upfront cost, delayed benefit |
| 0 | Maintain current policy (baseline branch) | Reference point |

Each plan is simulated over the remaining episode (at most 90 days) against the same 10 sampled weather/demand trajectories. The agent compares mean outcome and downside risk, commits the **first week** of its selected plan, and replans when new observations arrive (receding horizon).

These are illustrative interventions, not measured results or municipal policy advice.

## 4. Architecture

```mermaid
flowchart TD
    W[Authoritative world<br/>hidden true dynamics] --> O[Observation + snapshot]
    O --> T[Tool registry]
    T <--> P[LLM planning agent]
    T <--> M[MCP server<br/>same tools, external clients]
    T --> B[Branch manager]
    B --> F[Isolated rollouts<br/>agent's planning model]
    F --> E[Deterministic evaluation]
    E --> T
    P --> G[Decision gate<br/>validation + hard constraints]
    G --> W
    G --> A[Audit log]
    P -.spans.-> X[OpenTelemetry traces]
    T -.spans.-> X
    A --> R[Replay export]
    X --> R
    F --> R
    R --> UI[Replay website]
```

**Rules**
- The authoritative world is the only source of truth. Branches are isolated copies and can never mutate their parent.
- Only the decision gate can apply an action to the authoritative world, and only after schema validation and hard-constraint checks in code.
- Rollouts run on the **agent's planning model**, which may differ from the true dynamics (§6.3). The agent never sees true parameters or the hidden future.
- One tool registry, two front doors: the in-process planner and the MCP server call identical tool implementations. A parity test enforces this.

## 5. Locked design decisions (v1 defaults)

Values below are defaults in config files. Changing them after Phase 4 begins requires explicit approval and a note in the results.

| Decision | v1 value |
|---|---|
| Time step | 1 day |
| Episode length | 90 days |
| Replan cadence | Every 7 days, or immediately when storage falls below 25% of capacity (re-armed once storage recovers above 30%) or a pipe failure occurs |
| Planning horizon | Remaining days in the episode, at most 90 (shrinking horizon, v0.3) |
| Candidate plans per decision | 3–5 (LLM-proposed) + mandatory no-change baseline |
| Forecast samples per plan | 10 (shared across all plans in a decision) |
| Proposal/evaluation iterations | At most 2 per decision |
| Rollout budget per decision | 100 rollouts (equal for C and D) |
| Districts | 4 (incl. one with a hospital = high essential demand) |
| Units | Water in megalitres (ML), money in dollars ($), time in days |
| Simulator | Custom NumPy model (prebuilt tools evaluated as a v2 extension) |

## 6. Simulation engine

Headless Python, deterministic given a seed and an action sequence, independent of any rendering. Target speed: ≥ 2,000 simulated days per second per core, so a full decision (100 rollouts × up to 90 days) completes in well under a second.

### 6.1 World state

- Day; reservoir capacity `C` and storage `S_t`.
- Per district `k`: population, per-capita essential and discretionary demand, priority weight.
- Network: max daily throughput `Q_max`, leakage fraction `λ_t`.
- Repair projects: target leakage reduction, cost, duration, start day, status.
- Budget: remaining funds, cumulative spend.
- Restriction level `r_t ∈ {0,1,2,3}`.
- Pending emergency imports: volume, cost, arrival day.
- Satisfaction proxy `σ_t ∈ [0,1]`.
- Hidden (world only): true inflow trajectory, true parameters, scheduled disruptions.

### 6.2 Dynamics (documented water balance)

Per day `t`:

1. **Demand.** For each district, essential demand `e_k,t` is not reduced by restrictions. Discretionary demand is `g_k,t · (1 − ε · r_t / 3)`, where `ε` is restriction elasticity. Demand shocks scale both.
2. **Withdrawal.** Required withdrawal to meet demand through a leaky network: `W*_t = D_t / (1 − λ_t)`. Actual withdrawal `W_t = min(W*_t, Q_max, S_t + I_t + M_t)`.
3. **Delivery.** Delivered water `D'_t = W_t · (1 − λ_t)`; leakage `L_t = W_t · λ_t`.
4. **Allocation.** Essential demand is served first, proportional to population weighted by priority; discretionary demand is served from the remainder.
5. **Storage.** `S_{t+1} = min(C, S_t + I_t + M_t − W_t)`; overflow `O_t = max(0, S_t + I_t + M_t − W_t − C)`.
6. **Repairs.** A completed repair reduces `λ` by its configured amount after its duration elapses.
7. **Satisfaction.** `σ` moves toward a target that falls with restriction level and unmet demand (simple bounded update; documented as a simulation proxy, not a model of human behaviour).

Track unmet **essential** demand separately from unmet **discretionary** demand.

**Import delivery (v0.3).** Imports `M_t` arrive after a lead time and are delivered either into the reservoir (default) or directly to districts, bypassing the network, up to a daily district cap; district deliveries cannot be stored and any surplus is spilled and recorded. The mode is a world config value with an optional per-family override. Conservation holds in both modes.

### 6.3 Model mismatch

The agent plans with a **planning model**: the same equations with parameters that may be wrong. Mismatch is set per experiment condition:

| Level | Leakage `λ` error | Restriction elasticity `ε` error | Repair duration error | Forecast bias |
|---|---|---|---|---|
| None | 0 | 0 | 0 days | 0 |
| Moderate | ±20% | ±30% | +0–5 days | ±10% inflow |
| Severe | ±40% | ±60% | +0–14 days | ±25% inflow |

Errors are sampled once per episode from a seeded generator and recorded: leakage, elasticity and forecast-bias errors are a random sign times a magnitude drawn uniformly from [0.5x, x]; the repair delay is a uniform integer in [0, max] days. The agent is told mismatch *may* exist but never its values. It can infer them only from observed outcomes.

**Observation noise (v0.3).** Metered deliveries carry multiplicative noise (σ = 0.07) and observed inflow smaller noise (σ = 0.03), drawn from a separate OBSERVATION seed stream, so the world trajectory is identical with or without noise and true leakage cannot be computed exactly from one day of observations.

### 6.4 Actions (typed schemas, Pydantic)

- `SetRestriction(level: 0–3)`
- `SetDistrictPriority(weights: dict[district, float])` — essential service always first
- `StartRepair(project_id)` — budget and concurrency checked
- `OrderImport(volume_ml, days)` — budget, per-day delivery cap and lead time checked
- `NoChange()`

A **plan** is a short structured policy held over the horizon: restriction level, optional repair, optional import schedule, district priorities. Generated code is never an action. All costs, capacities, thresholds and durations live in YAML config.

### 6.5 Invariants (tested with pytest + Hypothesis)

- `0 ≤ S_t ≤ C` for all `t`.
- Water conservation: `S_{t+1} − S_t = I_t + M_t − W_t − O_t` exactly (to float tolerance).
- Delivered water ≤ demand, ≤ network capacity; essential is served before discretionary.
- Budget never negative; rejected actions leave state unchanged.
- Same seed + same actions ⇒ identical trajectory (byte-identical serialized state).
- Branch rollouts never mutate the parent snapshot.
- Planning-model rollouts never read hidden world state.

### 6.6 Forecast model (v0.3)

The planner's forecast model is public and **identical for every scenario family**; it is a test invariant that identical observations give identical forecasts whatever the family.

- **Inflow:** lognormal AR(1) (the world's φ and σ) continuing from the last observed inflow, around a mean estimated from observed inflows shrunk towards a public prior; scaled by the episode's forecast bias.
- **Demand:** the observed demand anomaly (metered deliveries ÷ believed nominal demand) decays at a forecast-only rate (default 0.9 per day), times fresh AR(1) noise.
- **Hazards:** in each sample a pipe failure and a demand surge may start on any future day with public daily probabilities (default 0.00767 each, so P(at least one in 90 days) = 0.5, the share of families containing that event); sizes and durations are drawn from public ranges (the union of the family ranges). At most one of each per sample; no new failure while one is observed.

## 7. Counterfactual branching

- Each branch records: branch ID, parent snapshot ID, plan, forecast-sample seeds, planning-model parameter hash, config hash.
- All plans in a decision share the **same** sampled futures (common random numbers) so comparisons are fair.
- World randomness and forecast randomness use separate, independent seed streams.
- Every decision includes a no-change baseline branch.
- **Rollout form (v0.3, Bertsekas rollout algorithm):** a candidate plan's actions apply from the decision day until the first point where the real loop would replan (the 7-day cadence, or earlier on a pipe failure or low-storage crossing, using the same rule as the world loop); from then on a reactive **base policy** decides at each replan point, on exact observations of the rollout's own simulated state, for the rest of the horizon. Base policy is configurable: `a_plus` (Variant A+; **default**, because the rollout algorithm improves on its base policy, so the base should be the strongest known static policy), `rule_controller` (Variant A's rules) or `hold_plan` (no further actions: the open-loop evaluation, kept as a diagnostic). The same rollout function serves C, C* and the future D `simulate_plan` tool. Branches record which base policy was used.
- Evaluation reports mean, lower-tail (10th-percentile) outcome and constraint violations per plan.
- Start sequential. Add process-level parallelism only if profiling shows a decision takes > 1 s.

## 8. Agent implementation

### 8.1 Tools

| Tool | Purpose |
|---|---|
| `observe_world()` | Current permitted observations |
| `get_forecast()` | Probabilistic inflow/demand forecast (samples or quantiles) |
| `list_actions()` | Valid actions, current costs and constraints |
| `simulate_plan(plan, n_samples)` | Roll the plan out on the first `n_samples` (1–10) of the decision's shared forecast samples, to the end of the episode, on the planning model with base policy A+ after the first replan point (§7). Charges one rollout per new sample to the decision's 100-rollout budget (the same as C); samples already run are not charged again |
| `compare_plans(plan_ids)` | Head-to-head table of any subset of the plans simulated in this decision, ranked on the samples **those plans** share (paired, common random numbers). Per plan: mean on shared samples, mean on all its samples, 90th-percentile (bad-tail) score on shared samples, paired difference to the best plan with its standard error, mean essential shortfall and spend. Numbers rounded for compactness (precision in `config/agent.yaml`). All numbers computed by code |
| `get_history(days)` | Past observations and earlier decisions with the **world decision gate's verdict and reason** (lets the agent notice mismatch and rejected decisions) |
| `propose_commit(plan_id, rationale)` | Submit to the decision gate |

All tool inputs/outputs are Pydantic models, with units (ML, $, days) in field names and descriptions. The registry (`agents/tools.py`) enforces the per-variant tool set (B has no `simulate_plan` or `compare_plans`), call limits, the rollout budget, plan-space validity and isolation: it is built from planner-side data only (observation, planning and forecast models, shared forecast samples, public config). Tool outputs never name the scenario family, a seed or the config hash. Bad calls return a typed error instead of raising.

### 8.2 Planning loop

Explicit bounded, **staged** loop: code calls the tools, the LLM only chooses (free-form tool calling is available through the MCP server in Phase 3c and is not part of the experiments):

1. Code calls `observe_world`, `get_forecast`, `list_actions` and `get_history` and puts their outputs in the prompt.
2. **D:** the LLM proposes 3–5 plans from C's plan library, each with `n_samples` (1–10). Code validates the plan space, feasibility and that the rollouts fit the budget, adds the no-change baseline (with the smallest `n_samples` given, minimum 1), simulates every plan and ranks them with `compare_plans`.
3. **D:** the LLM commits a simulated plan (or the baseline), or revises once with new plans and sample counts (samples already run are not charged again), sees a head-to-head table of the revised plans, and then must commit (any plan simulated in the decision).
   **B:** the LLM commits one plan from the context alone.
4. `propose_commit` checks the plan against hard constraints in code; the world applies it only through the decision gate (`simulation/gate.py`).

- Structured outputs (one JSON object per step) for plans and decisions.
- Invalid output (unparseable, schema-invalid, outside the plan space, infeasible, over budget, committing an unsimulated plan, backend error) ⇒ one bounded retry with the error shown ⇒ deterministic fallback to **Variant A+** (zero rollouts). Exceeding the LLM-call limit also falls back. Fallback rate is reported per variant and per family.
- Record a concise decision rationale, tool calls and evidence references. Do not require or expose private chain-of-thought.
- The LLM recommends; code enforces hard constraints and computes all scores.

### 8.3 MCP server

- Built with the official MCP Python SDK; exposes the tools in §8.1 over stdio (local). Streamable HTTP is not part of v1 (v0.3.3).
- Wraps the same tool registry used by the in-process planner. **Parity test:** identical inputs through MCP and in-process give identical outputs.
- Experiments call tools in-process for speed; the MCP server is for interoperability and demos (e.g., connecting a desktop AI assistant to the city).
- Read-only tools are safe by default; `propose_commit` through MCP still passes the decision gate.
- **Session semantics (v0.3.3):** one server process plays one development-seed episode with Variant D's tools and limits; the family, seed and mismatch level are server-side choices never sent to the client. An accepted `propose_commit` sends the plan to the world gate and runs the world to the next replan point. One refused `propose_commit` per decision is allowed (the planner's retry allowance); a second applies the A+ fallback. A world-gate rejection uses up the decision (the day runs; the verdict appears in `get_history`); an exhausted rollout budget returns `budget_exhausted`; reaching the per-decision tool-call limit without a commit applies the A+ fallback; a silent client leaves the world paused (logged `incomplete` when the session closes); after day 90 every call returns `episode_over`. Decisions and the outcome are logged on the server side only.

### 8.4 Model clients

- One `LLMClient` interface (`agents/llm_clients.py`) with backends: **mock** (deterministic, for tests and smoke runs; the default) and **hosted**: the Anthropic API through the official `anthropic` Python SDK (`agents/anthropic_client.py`). A **local** open-weights backend is optional and later (v0.3.2).
- Models (v0.3.2): **`claude-sonnet-5-5` with thinking off** (primary, fixed after the Phase 3b pilot) and **`claude-haiku-5-5`** (secondary arm). `claude-opus-5-5` stays in config but out of experiments for now (it cannot turn thinking off and always runs adaptive thinking). Model ids, prices (with source and date), effort and thinking settings live in `config/agent.yaml`; every result file records the requested and served model, the SDK and API versions, prices, real token counts and computed cost.
- Hosted requests use structured outputs (JSON schema) for every reply, no sampling parameters (these models reject them), thinking off by default (Sonnet 5.5: `between_tools`; Haiku 5.5: `disabled`), an explicit effort level, and prompt caching on the static system block (plus the conversation so far when D will extend it). No server-side refusal fallback. Thinking content, if thinking is enabled, is never stored, logged or shown; only that it was on and its token count.
- **Requests (v0.4).** The SDK's own retries are off; the client makes up to 1 + `http_retries` (2) attempts with a `request_timeout_s` (45 s) timeout each. It retries connection errors and timeouts, and HTTP 408, 409, 429 and ≥ 500 (overridden by an `x-should-retry` header). The wait is the server's `retry-after-ms` / `retry-after` (capped at `retry_after_max_s`, 60 s), else `min(0.5 · 2^i, 8)` s minus up to 25% seeded jitter. Every attempt is logged (outcome, latency, status, request id, retryable, retry-after, wait). A call whose attempts all fail is a backend error (retry, then A+ fallback, §8.2); configuration, authentication, permission and billing errors stop the run. **Stop rules (v0.4, before any test seed):** HTTP 400 (also a reached spend limit), 401, 402 (billing / insufficient credit) and 403, and any `billing_error`, `authentication_error` or `permission_error` response, stop the run on the first attempt, even if `x-should-retry` says `true`; a call whose **every** attempt is a transport failure (HTTP 429, including giving up on a too-long `retry-after`; a timeout; a lost connection; in any mix) also stops the run instead of falling back to A+ (v0.4.1). Only a call with at least one HTTP 408, 409 or ≥ 500 among its failed attempts still takes the backend-error path (retry, then A+). A stopped run is resumable (§9.5): the unfinished episodes are discarded and re-run.
- **Config hashes (v0.4).** `decision_config_hash` covers every agent setting that can change a decision: `rule_controller`, `static_rule`, `search` (incl. `rollout_budget`), `plan_library`, and `llm` (`backend`, `model`, `temperature`, `max_tokens`, `prompt_version`, `prompt_significant_digits`, **`max_retries`** (invalid-output retries before A+), `max_llm_calls_per_decision`, `max_tool_calls_per_decision`, `plans_per_proposal_min/max`, `revision_rounds`, `revision_plans_max`, `history_days`, `compare_score_decimals`, `compare_ml_decimals`, and under `hosted`: `thinking`, `effort`, `max_tokens_by_step`, `thinking_allowance_tokens`, `cache_ttl`, `cache_conversation`, and per model `thinking_off`, `max_prompt_tokens`). It excludes **transport** settings (`request_timeout_s`, `http_retries`, `retry_backoff_initial_s`, `retry_backoff_max_s`, `retry_jitter_frac`, `retry_jitter_seed`, `retry_after_max_s`, `cost_cap_usd`, `worst_case_chars_per_token`) and **accounting** settings (`api_key_env`, `env_file`, `pricing_source`, `pricing_checked`, `llm.cache_path`, per-model prices). `agent_config_hash` covers the whole config. Tests pin both lists.
- The API key comes from `ANTHROPIC_API_KEY` in the environment or the git-ignored `.env` (`.env.example` lists it without a value); it is never printed, logged or written.
- All LLM responses are cached by (prompt hash, model, params) for replay. Live hosted responses are not deterministic.

### 8.5 Observability

- Instrument planner and tools with OpenTelemetry using the GenAI semantic conventions (`gen_ai.*` attributes): one trace per decision, spans for each LLM call and tool call, with token counts and latency.
- Export to local OTLP/JSONL; view in any open-source OTLP viewer (e.g., Jaeger or Arize Phoenix). v1 writes JSONL; an OTLP exporter is not wired yet (v0.3.3).
- Spans never carry prompt or reply text, the scenario family, a seed, the config hash or true parameters; episodes are linked by an opaque id (v0.3.3).
- The replay exporter reads traces to build the Agent Console, so what the website shows is exactly what ran.

## 9. Evaluation

### 9.1 Pre-registered primary analysis

- **Comparison:** Variant D vs Variant C.
- **Condition:** moderate mismatch, all four scenario families, held-out test seeds, 100-rollout budget per decision, model **`claude-sonnet-5-5` with thinking off** (v0.3.2; was "local model"). Fixed after the Phase 3b pilot (dev seed 0): 228/228 valid replies, no runaways, retries or fallbacks; adaptive thinking barely thought at effort medium (134 tokens per B episode, none on D) and had 4 runaways.
- **Metric:** episode objective score (§9.2), paired by (family, seed): D and C play the identical world (same world config hash, checked). 4 families × 30 test seeds = 120 pairs.
- **Normalization (v0.4):** each score is divided by Variant A's mean raw score on the 10 development seeds for the same family and mismatch level (A's score depends on the mismatch level because the true world does).
- **Estimate:** mean over all 120 pairs of the normalized difference D − C (negative = D better).
- **Interval (v0.4):** 95% percentile bootstrap, **stratified by family**: each of 10,000 resamples draws each family's 30 pairs with replacement within that family and takes the pooled mean; numpy generator seeded `20261205` (`config/experiments.yaml: analysis`).
- **Win/tie/loss (v0.4):** per pair, on raw scores; a tie only when the scores are exactly equal.
- **Timed-out episodes (v0.4):** an LLM episode that exceeds its wall-time limit (§9.5) uses A+ for its remaining decisions, is scored and flagged `timed_out`, and **stays in the primary analysis**. **Sensitivity analysis:** the same estimate, interval and counts without the pairs whose D episode timed out. The number of timed-out episodes is reported per variant and family.
- **Reported alongside (v0.4):** per family, the normalized and **raw (unnormalized)** mean scores of D, C and A+, the mean raw terms, D − C with its own bootstrap interval (seed `[20261205, family index]`) and W/T/L; A's reference values; and LLM rates (fallback, timeout, invalid and retried calls, attempts, tokens, time and cost per episode).
- **Backend-error fallbacks (v0.4.1):** a D episode in which **any** backend error caused an A+ fallback is **re-run, not kept**. This covers transport failures (timeout, lost connection, HTTP 429), which normally stop the run (§8.4) but are covered here too, and server errors (HTTP 5xx, 408, 409), which still take the retry-then-A+ path. The episode's result line is moved to an archive file in the run directory (never deleted) and the episode is run again under the same run ID. This is decided from the fallback reasons in the decision records only, **without looking at the episode's scores**: a reason `backend error: API error … (HTTP s)` with s ≥ 500 or s ∈ {408, 409, 429}, or `backend error: connection error …` / `backend error: timeout …`. Archived episodes' scores are not reported. Fallbacks from invalid model output (including refusals and cut-off replies, which are also reported as `backend error: model declined …` / `reply cut off …`), the call limit or the episode time limit are kept, as before.
- **Code versions:** the analysis lists every `git_commit` present in its input files, with line counts and dirty-tree counts.
- **Inputs:** the analysis reads only files named `episodes.jsonl` (a run's live results) and refuses anything else, so archive files (`archived_*.jsonl`) and backups cannot be analysed by mistake.
- **Rules:** the analysis refuses incomplete pairing; an analysis over development seeds is labelled "dev (not results)". Implemented in `experiments/analysis.py`; changing any of the above needs owner approval.
- Everything else is secondary or exploratory and labelled as such.

### 9.1b Pre-registered confirmatory run: mismatch none and severe (v0.4.2)

**Origin and status.** These hypotheses come from an **exploratory, post-hoc** analysis of run A (`grid-v04`, moderate mismatch, test seeds 1000–1029; `exploratory/`, committed `c79745a`). They are registered here, and tagged `prereg-v04.2`, **before any episode at mismatch none or severe is run**, as **confirmatory** tests. Nothing about D, C, the objective, the prompts or the budget changes.

**Run.** Run ID `confirm-v04`: variants A, A+, C and D (no B), mismatch `none` and `severe`, all 4 families × **30 fresh confirmation seeds (2000–2029)**, rollout budget 100, `claude-sonnet-5-5` with thinking off, harness rules as in v0.4.1 (stop rules §8.4; D episodes with backend-error fallbacks are re-run, §9.1). The confirmation seeds were never used before this run: their worlds are independent of the test seeds that suggested the hypotheses (a seed's world is identical at every mismatch level, and in drought and demand surge A+ does not depend on the mismatch level at all, so re-using test seeds would have re-tested the same worlds). They sit behind the same opt-in as test seeds (`--allow-test-seeds`). Cost estimated from the 120 grid-v04 D episodes: 240 D episodes, ~6,670 calls, ~$37.4, ~1.0 h with 4 workers; A, A+ and C cost nothing.

**Statistics (all hypotheses; `experiments/confirm.py`, `confirmation` in `config/experiments.yaml`).** Scores are normalized per family and mismatch level by Variant A's mean raw score on the 10 development seeds (as §9.1). For each hypothesis h: the paired mean normalized difference over the family's 30 seeds; a percentile bootstrap with 10,000 resamples of the pairs (numpy generator seeded `[20261206, h]`), reported with its 95% interval; a **one-sided p-value** = the share of resampled means on the wrong side of 0 or at 0, floored at 1/10,000. **Holm–Bonferroni across H1–H6 at family-wise α = 0.05.** Win/tie/loss counts on raw scores (tie = exactly equal). The analysis refuses an incomplete run (every D, C and A+ episode at both levels) and any D episode with a backend-error fallback (§9.1: re-run it first). No hypothesis is dropped or added after the first episode.

| # | Hypothesis (direction) | Level | Comparison | Basis (exploratory, run A, moderate mismatch) |
|---|---|---|---|---|
| H1 | D scores worse than C in **drought** (mean normalized D − C > 0) | none | D vs C, drought | +0.063 [+0.039, +0.093], 28 of 30 seeds lost; the D − C spend gap appears for every sign of every mismatch error |
| H2 | Same as H1 | severe | D vs C, drought | as H1 |
| H3 | A+ scores better than C in **demand surge** (A+ − C < 0) | none | A+ vs C, demand_surge | A+ best of A+/C/D on 28 of 30 seeds |
| H4 | A+ scores better than D in **demand surge** (A+ − D < 0) | none | A+ vs D, demand_surge | as H3 |
| H5 | Same as H3 | severe | A+ vs C, demand_surge | as H3 |
| H6 | Same as H4 | severe | A+ vs D, demand_surge | as H3 |

**Pre-specified mechanism checks (reported at each level, not in the Holm family).**
- **M1 (drought):** D's mean spend exceeds C's (paired difference, bootstrap 95% interval, generator `[20261206, 100 + level index]`); the number of episodes in which D and C start `pressure_mgmt`.
- **M2 (demand surge):** mean restriction level before the true surge onset (hidden world data, offline only) is ordered A+ > C > D; seeds whose surge starts on day 0 are skipped and counted.
- **M3 (all four families pooled):** C beats D in more than half of the non-tied pairs (exact one-sided sign test). Basis: 78 of 118 non-tied pairs at moderate mismatch.

M1's repair counts and M2 need what each policy did, which the A+ and C result lines do not record; they come from an exact, cache-only replay of the run (`exploratory.replay`, which stops on any score or action mismatch), passed to the analysis with `--rows`.

**Not hypothesized.** No directional prediction for pipe failure or combined (heavy-tailed, driven by rare essential-shortfall events: at moderate mismatch the 5 largest pairs carry ~60% of the absolute difference), and none for how D − C changes between levels; both are reported descriptively with intervals (secondary question 3). Levels are compared across seed sets (moderate on test seeds, none and severe on confirmation seeds), so a change between levels mixes the mismatch effect with the seed sets; this is stated wherever such a change is reported.

**Interpretation rules.** A hypothesis is supported only if it survives Holm. A hypothesis that does not is reported as "not supported", not as evidence of no difference. All results are reported with equal prominence whether they support or contradict the hypotheses (§2).

**Commands.**
```bash
python -m experiments.run --run-id confirm-v04 --variants A A+ C D --arms claude-sonnet-5-5 \
    --mismatch none severe --seeds confirm:0-29 --allow-test-seeds \
    --estimate-from results/experiments/grid-v04/episodes.jsonl --cost-cap 50 [--yes]
python -m exploratory.replay --run-id confirm-v04 --families drought demand_surge \
    --variants A+ C D --allow-test-seeds --out results/analysis/confirm-v04-rows.json
python -m experiments.confirm results/experiments/confirm-v04/episodes.jsonl \
    --name confirm-v04 --rows results/analysis/confirm-v04-rows.json
```

### 9.2 Objective (lower is better)

Raw score = Σ weight × term ÷ scale, with fixed physical scales derived from config. Reported episode scores divide the raw score by Variant A's (rule controller) mean raw score on development seeds for the same family (1.0 = as good as A). Planning uses the raw score; dividing by a positive constant never changes a ranking. Planning rollouts run to the end of the episode, so plans and episodes are scored by the same objective.

| Term | Scale | Weight (v0.3) | v0.2 weight |
|---|---|---|---|
| Unmet essential demand (ML) | 10% of 90-day nominal essential demand | 0.405 | 0.45 |
| Discretionary shortfall (ML): unplanned unmet + 0.5 × demand removed by restrictions | 90-day nominal discretionary demand | 0.135 | 0.15 |
| Total spending ($) | initial budget | 0.18 | 0.20 |
| Severe shortage days (storage < 10% or any essential shortfall) | episode days | 0.135 | 0.15 |
| Satisfaction loss (1 − mean σ) | 1 | 0.045 | 0.05 |
| Terminal reserve deficit `max(0, 0.25·C − S_end)` (ML) | 0.25·C | 0.10 | — |

v0.3 weights are the v0.2 weights × 0.9 plus 0.10 for the terminal reserve term. Implied exchange rates (spend weight and budget scale as the numeraire): essential shortfall ≈ $52,500/ML; unplanned discretionary shortfall ≈ $1,680/ML; restriction-curtailed discretionary demand ≈ $840/ML; one severe-shortage day ≈ $83,300 (on top of the water terms). Hard constraints (negative budget, capacity violation) are infeasible and never traded off. Weights and normalization constants are published with results, with raw term values reported alongside normalized scores.

### 9.3 Variants

| Variant | Decision method | v1? |
|---|---|---|
| A | Fixed rule-based controller (threshold restrictions + repair when affordable) | ✅ |
| A+ | Static rule found at the Phase 2 gate: restriction level 3 always, plus the emergency repair once a failure unlocks it and the budget covers it; family-blind. Reported alongside every comparison; also the default rollout base policy (§7) | ✅ |
| B | LLM with observations and forecasts, **no** simulation tool | ✅ |
| C | Non-LLM search: successive halving over a discretized plan library under the same 100-rollout budget | ✅ |
| C* | Exhaustive search over the plan library (unbudgeted reference ceiling) | ✅ |
| D | LLM planning with counterfactual simulation | ✅ |
| E | D + persistent cross-episode memory | v2 |

Report LLM calls, tokens, wall-clock time and fallback rate (per variant and per family) separately from rollout counts. Optional later exploratory variant, outside the primary analysis and not built: D with richer conditional plans (e.g. "import if storage < 30%"), which C's library cannot express. The primary analysis (§9.1, D vs C) is unchanged by A+; A+ is reported next to every comparison as the strongest known static policy.

### 9.4 Experiment grid

- Scenario families: drought, demand surge, pipe failure, combined.
- Mismatch levels: none, moderate, severe.
- Seeds: 10 development seeds per family for tuning; **30 held-out test seeds** per family × mismatch level for reporting. Never tune on test seeds. **30 confirmation seeds (2000–2029)** per family for the §9.1b confirmatory run only (v0.4.2).
- Mismatch none and severe (v0.4.2): run as the §9.1b confirmatory run on the confirmation seeds, with A, A+, C and D; **B is not run at none or severe**, so secondary question 3 covers A, A+, C and D. The main grid on test seeds is moderate mismatch only.
- Main grid model: the primary model (§9.1: `claude-sonnet-5-5`, thinking off) (v0.3.2).
- Secondary model arm: B and D with `claude-haiku-5-5` on moderate mismatch, 20 seeds per family (v0.3.2; was "the hosted model"). A small local model is optional and later.
- Budget sweep: **dropped (v0.4.2, owner decision 2026-12-06).** In the primary run (`grid-v04`, rollout budget 100, moderate mismatch, 120 D episodes, 1,660 D decisions) D used a mean of 49.0 rollouts per decision and never more than 60 (0 rollouts ×1, the one fallback; 30 ×20; 40 ×306; 50 ×1,144; 60 ×189; source: `rollouts_used` in `results/experiments/grid-v04/episodes.jsonl`). A larger budget (200) therefore cannot change what D does, and C cannot run below 60 rollouts per decision (one per library plan), so the lower budgets (25, 50) have no matched C comparison. The decision rests on rollout-usage counts only, not on any score, and was made before any sweep episode on test seeds; the only non-100 D episodes are two development-seed estimation episodes in `pilot-4` (seed 1, budgets 25 and 200), not used for it. `grid.sweep_budgets` and `grid.sweep_seeds_per_family` stay in the config, unused.

### 9.5 Compute and cost estimate

- ~13 decisions per episode × ~5 LLM calls per decision ≈ **65 calls/episode** (planning upper bound; the staged loop makes about 1 call per decision for B and 3 for D).
- Main grid (primary model `claude-sonnet-5-5`, thinking off): 2 LLM variants × 4 families × 3 levels × 30 seeds = 720 episodes; primary analysis alone: D × 4 families × 30 seeds = 120 episodes. Secondary Haiku arm: 160 episodes.
- **Cost model (v0.3.2):** cost per call = Σ tokens × published price per token type (uncached input, 5-minute and 1-hour cache writes, cache reads, output including thinking), from the API's reported usage and the prices in `config/agent.yaml` (with source and date). Projections use measured per-episode cost and runtime from the Phase 3b pilot (dev seeds only), not assumptions.
- **Cost controls (v0.3.2):** every hosted run prints a token and cost estimate before any call and runs only with explicit confirmation; a **hard cost cap per run ID** (config, default $5, counted across resumes) stops the run cleanly, before any call whose worst-case cost could cross it; the unfinished episode is discarded and a resume (with a higher cap) re-runs it, replaying its earlier calls from the response cache at no cost. Every result file records model, real tokens and computed cost.
- **Unconfirmed spend (v0.4):** a timed-out or disconnected attempt keeps its worst-case cost as unconfirmed spend (counts against the cap, reported separately); HTTP error responses are assumed unbilled.
- **Harness (v0.4):** episodes run in parallel threads (`harness.workers`, 4) sharing one thread-safe client, response cache and cost meter. Each LLM episode has a wall-time limit (`harness.episode_timeout_s`, 600 s), checked before each decision and each LLM call: once past it, the planner uses A+ for the current and all later decisions. A call in flight is not cut, so an episode can overrun by up to one call (3 × 45 s plus waits).
- Simulation cost is negligible (§6).
- **No full experiment is launched without approval.** Provide the command, number of episodes, estimated LLM calls, runtime and cost first.

### 9.6 Reporting

Paired differences with intervals, failure rates, fallback rates, and representative **unsuccessful** decisions alongside successes. Log model/version, prompts, config hashes and seeds for every run. Results are resumable (append-only JSONL keyed by run ID).

Each result line (v0.4) records: the episode key (arm, variant, family, mismatch, seed, rollout budget), run ID, git commit and dirty flag, world config hash, decision and full agent config hashes, model metadata, raw score and raw terms, wall time, decisions, `timed_out` and its day, and for LLM variants calls, attempts (timeouts, connection and HTTP errors, waits), tokens, cost, unconfirmed cost, latency percentiles, rollouts and the full decision records.

### 9.7 Known limitations

- **Repair valuation.** Repair costs are charged in full while only the benefit within the 90-day episode is counted, which likely undervalues repairs (their leakage reduction persists beyond the episode). This is one reason search that buys repairs loses to the no-repair static rule A+. v2 extension: amortized capital cost (charge repairs over their service life).
- **Static rule beats search (Phase 2 finding).** A family-blind static rule (r3 + emergency repair on failure) outperforms C* out of sample; search over the plan library overspends on repairs/imports under the 90-day objective. Results are reported with A+ alongside so this is visible.
- Observed demand under shortfall is a lower bound (meters show served water only), so forecasts can understate an ongoing surge when supply binds.

## 10. Web application (v1: 2D replay)

Static site that loads versioned replay JSON produced by the exporter.

**Pages**
- **World:** reservoir level, district supply vs demand, alerts, budget over the 90 days.
- **Timeline explorer:** branching tree per decision; side-by-side fan charts of the candidate futures; the chosen branch versus what actually happened.
- **Agent console:** tool calls, rationale, scores and rejected plans, built from traces.
- **Results:** variant comparison with confidence intervals, mismatch degradation, cost and latency, failure examples.
- **City view (v0.5):** an animated 2D map of the city water system (reservoir, districts, pipes, imports, restrictions), driven by an episode's recorded daily history.
- **Planner race (v0.5):** A+, B, C and D on the same world (B added by the owner during Phase 5) side by side, from their exports, with one shared day scrubber. Replay only: nothing is simulated in the browser.

Every number the site displays is checked in CI against the exported or analysed source (a numbers-match test per page).

Always visually distinguish **actual simulated history** from **hypothetical branches**, and show uncertainty, rejected plans and failures.

**v2:** stylized 3D city (Three.js / React Three Fiber, low-poly assets with verified licenses or procedural geometry), and an optional FastAPI backend for live runs with rate limits. Never expose API keys in the browser.

## 11. Technology stack

| Layer | Technology |
|---|---|
| Simulation | Python 3.11+, dataclasses, NumPy |
| Validation & config | Pydantic v2, YAML |
| Agent | Explicit bounded, staged tool loop; `LLMClient` interface |
| Hosted LLM | Official `anthropic` Python SDK (Claude Sonnet 5.5 thinking off primary, Haiku 5.5 secondary; Opus 5.5 configured, unused) (v0.3.2) |
| Tool protocol | Official MCP Python SDK |
| Local LLM | Optional, later (e.g. Ollama) (v0.3.2) |
| Observability | OpenTelemetry SDK, GenAI semantic conventions, OTLP/JSONL export |
| Persistence | JSONL; SQLite only if needed |
| Evaluation | pandas, SciPy (bootstrap), matplotlib |
| Quality | pytest, Hypothesis, pyright, ruff |
| CI | GitHub Actions |
| Frontend | React, TypeScript, Vite, a charting library (e.g., Recharts or visx) |
| Deployment | Static hosting (e.g., GitHub Pages) |

CPU-only, open-source dependencies. The mock client and fallback let the whole system run offline at no cost; only hosted runs need the API and cost money.

## 12. Repository structure

```text
butterfly/
  SPEC.md  CLAUDE.md  README.md
  config/            world.yaml  agent.yaml  scenarios.yaml  experiments.yaml
  simulation/        state.py  engine.py  actions.py  scenarios.py  forecast.py  mismatch.py  gate.py
  counterfactual/    snapshots.py  branches.py  evaluate.py
  agents/            tools.py  planner.py  schemas.py  prompts.py  baselines.py  search.py  llm_clients.py
                     anthropic_client.py  costs.py  env.py          # hosted backend (v0.3.2)
  mcp_server/        server.py
  telemetry/         tracing.py
  experiments/       run.py  analyze.py
  replay/            schema.py  export.py
  web/               # React replay site
  tests/             unit/  property/  integration/  evals/
  .github/workflows/ ci.yml
  results/           # git-ignored
  .env.example  .gitignore  pyproject.toml
```

## 13. Build plan (full-time estimates)

One phase per Claude Code session (or several sessions). Do not start the next phase until the acceptance checks pass.

| Phase | Weeks | Deliverable | Acceptance check |
|---|---|---|---|
| 1 | 1–1.5 | Simulator, config, mismatch model, rule controller (A) | Invariants pass under Hypothesis; byte-identical seeded replay; ≥ 2,000 sim-days/s |
| 2 | 1.5–2.5 | Snapshots, branching, evaluation, search baselines (C, C*) | Parent isolation; common random numbers verified; **decision-relevance gate** (below) |
| 3 | 2.5–4 | Tool registry, mock/local/hosted clients, planner (B, D), decision gate, MCP server, tracing | Mocked tool-call tests; bounded retry + fallback; MCP parity test; traces show every call; end-to-end 90-day demo |
| 4 | 4–5.5 | Experiment harness, CI evals, main grid, multi-model sub-study | Matched seeds; no hidden-state leakage test; resumable runs; CI passes on cached responses; primary analysis produced |
| 5 | 5.5–7.5 | Replay exporter + 2D website: Results, Agent console, World, Timeline explorer, city view and planner race (v0.5), polish | Site loads real exported runs; displayed numbers match engine output (automated check, every page) |
| 6 | 6.5–7 | Report, README, architecture diagram, demo video, post | Every claim traces to a result file; limitations documented |

**Go/no-go gates**
- **End of Phase 2 — decision relevance (v0.3 targets, development seeds only, per family):** the no-change policy has essential shortfall or ≥ 1 severe day in ≥ 60% of seeds; C* reduces mean essential shortfall by ≥ 70% vs no-change (the binary no-shortfall rate is also reported); the median best–worst plan spread within a decision is reported; C* selects different best plans across seeds and across families, counted over all decisions; the best family-blind fixed policy (one plan re-issued at every decision, selected on dev seeds 0–4 by mean A-normalized score across families) is compared with C* on dev seeds 5–9 (target: C* better by ≥ 10% in 3 of 4 families) — **reported as a finding, not gating** (owner decision at the end of Phase 2; outcome: a family-blind static rule (r3 + emergency repair on failure) outperforms C* out of sample; search over the plan library overspends on repairs/imports under the 90-day objective); C beats A on average (reported). Gate output reports day-90 storage per variant, raw terms, normalized scores and C* decision time. If the gate fails, propose a retune and apply it only with approval.
- **End of Phase 3 — runtime and cost:** measured calls/episode, seconds/call and dollars/episode (v0.3.2) must make the Phase 4 grid feasible; otherwise reduce seeds and record the change before running.

**v2 extensions (after v1 is published)**
- 3D city view (~2 weeks).
- Variant E: persistent memory with a separately defined sequential-scenario protocol and no test leakage (~2 weeks).
- Learned surrogate: train a small neural model of the dynamics, let the agent plan with it, and measure the decision-quality cost (~1–2 weeks).
- Run the agent on an established water modelling tool (e.g., Pywr or WNTR) via an adapter to test generality (~2 weeks).
- Amortized capital cost for repairs, so long-lived investments are not undervalued by the 90-day episode (§9.7).
- Live what-if mode (v0.5): run the simulator in the browser so a visitor can play a world against D's recorded decisions or move what-if sliders that re-run C. Preferred route: the Python engine itself under Pyodide in a web worker, so results match the Python engine exactly (checked in CI by replaying exported episodes in the browser and comparing fingerprints); a TypeScript port would need a bit-exact copy of NumPy's seeding and draws and a parity test on every engine change. Measured 2026-12-07 (Python 3, this machine): one 90-day episode takes 2 ms for A or A+ and 0.9 s for C (14 decisions); Pyodide core is about 6.3 MB gzipped (npm `pyodide` 314.0.8) before NumPy and Pydantic; speed under Pyodide not measured (typically 1.5–3× slower). D cannot run live (no API key in the browser); live play shows the world's true parameters to the visitor (~3–5 days).
- Fewer simulated futures (v0.4.2): does D degrade when its rollout budget binds (e.g., 25 or 50 per decision, below the ≤ 60 it used at 100)? Needs a C comparator that works below 60 rollouts (§9.4).

## 14. Rules for Claude Code

- Read SPEC.md before implementing. Work on one phase at a time.
- Start each session with a short implementation plan. Keep modules small and fully typed.
- All tunable parameters live in config with units documented.
- Keep simulation, agent, evaluation, telemetry and rendering separate.
- Test deterministic replay, branch isolation, hard constraints, MCP parity and no hidden-state leakage.
- Never expose hidden future state or true parameters to the planner, the tools or the MCP server.
- Do not change the objective, the primary analysis or experiment definitions without approval.
- Do not launch experiments beyond smoke tests without approval; give the command, runtime and cost estimate.
- Do not add dependencies outside §11 without noting why.
- Never commit secrets, `.env`, LLM caches containing sensitive data, or large generated results.
- Run ruff, pyright and pytest before every commit; report failures and deviations explicitly.
- End each phase with: summary, test results, benchmark numbers where relevant, deviations from spec, next steps.

## 15. Portfolio and LinkedIn

Write the post **only after Phase 4 results exist**, and lead with the finding rather than the architecture.

Working hook (v0.6; fill with real numbers from `docs/report.md`):
> I gave an AI agent the ability to simulate alternate futures before acting, then tested whether that actually helps. It made the agent much better than the same model without simulation, but no better than plain search on the same budget, and a simple fixed rule beat both on demand surges.

(The v0.4 hook said "here's when it beat plain search"; the pre-registered result is that it did not, so the hook must not imply it.)

45-second demo storyboard:
- 0–5 s: reservoir falling; crisis alert.
- 5–15 s: agent proposes plans; the world branches.
- 15–25 s: candidate futures play side by side with uncertainty bands.
- 25–35 s: comparison; chosen action committed; later, what actually happened.
- 35–45 s: measured results vs baselines; links to demo and repo.

Resume line template:
> Built an LLM agent that tests counterfactual futures before acting (MCP tool server, OpenTelemetry tracing, CI evals); evaluated against rule-based and search baselines across N seeded crisis scenarios under model mismatch, finding [measured result].

Never invent or round up performance numbers. Label any illustrative footage as illustrative.

## 16. Definition of success

v1 is successful when it has: a reproducible, tested simulator; an agent that genuinely uses isolated rollout tools; a fair, pre-registered comparison against rule-based and search baselines under model mismatch; an MCP server and traces that show exactly what the agent did; and a public replay site of the branching process. It remains a success if the LLM does not beat search, as long as that is reported honestly.

This specification is a plan. It does not claim that any code, experiments or results exist yet.
