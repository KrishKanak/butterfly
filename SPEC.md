# BUTTERFLY — Counterfactual Intelligence Engine

> What if an AI agent could test possible futures before making a decision?

**Status:** Project specification · v0.2 (supersedes v0.1)
**Scope of this version:** v1 = a complete, evaluated, publicly demoable system. Anything marked **v2** is a stretch goal and must not start until v1 is finished.

---

## 0. What changed from v0.1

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
2. Does a small local model with simulation match or beat a frontier hosted model without simulation?
3. How does performance degrade as model mismatch grows (none → moderate → severe), and which variants degrade most gracefully?
4. Does exploring more futures (rollout budget sweep) justify the extra computation?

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

Each plan is simulated over a 30-day horizon against the same 10 sampled weather/demand trajectories. The agent compares mean outcome and downside risk, commits the **first week** of its selected plan, and replans when new observations arrive (receding horizon).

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
| Replan cadence | Every 7 days, or immediately when storage < 25% of capacity or a pipe failure occurs |
| Planning horizon | 30 days |
| Candidate plans per decision | 3–5 (LLM-proposed) + mandatory no-change baseline |
| Forecast samples per plan | 10 (shared across all plans in a decision) |
| Proposal/evaluation iterations | At most 2 per decision |
| Rollout budget per decision | 100 rollouts (equal for C and D) |
| Districts | 4 (incl. one with a hospital = high essential demand) |
| Units | Water in megalitres (ML), money in dollars ($), time in days |
| Simulator | Custom NumPy model (prebuilt tools evaluated as a v2 extension) |

## 6. Simulation engine

Headless Python, deterministic given a seed and an action sequence, independent of any rendering. Target speed: ≥ 2,000 simulated days per second per core, so a full decision (100 rollouts × 30 days) completes in well under a second.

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

### 6.3 Model mismatch

The agent plans with a **planning model**: the same equations with parameters that may be wrong. Mismatch is set per experiment condition:

| Level | Leakage `λ` error | Restriction elasticity `ε` error | Repair duration error | Forecast bias |
|---|---|---|---|---|
| None | 0 | 0 | 0 days | 0 |
| Moderate | ±20% | ±30% | +0–5 days | ±10% inflow |
| Severe | ±40% | ±60% | +0–14 days | ±25% inflow |

Errors are sampled once per episode from a seeded generator and recorded. The agent is told mismatch *may* exist but never its values. It can infer them only from observed outcomes.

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

## 7. Counterfactual branching

- Each branch records: branch ID, parent snapshot ID, plan, forecast-sample seeds, planning-model parameter hash, config hash.
- All plans in a decision share the **same** sampled futures (common random numbers) so comparisons are fair.
- World randomness and forecast randomness use separate, independent seed streams.
- Every decision includes a no-change baseline branch.
- Evaluation reports mean, lower-tail (10th-percentile) outcome and constraint violations per plan.
- Start sequential. Add process-level parallelism only if profiling shows a decision takes > 1 s.

## 8. Agent implementation

### 8.1 Tools

| Tool | Purpose |
|---|---|
| `observe_world()` | Current permitted observations |
| `get_forecast()` | Probabilistic inflow/demand forecast (samples or quantiles) |
| `list_actions()` | Valid actions, current costs and constraints |
| `simulate_plan(plan, horizon, n_samples)` | Run isolated rollouts on the planning model; charges the rollout budget |
| `compare_plans(branch_ids)` | Deterministic metrics, tail risk, violations |
| `get_history(days)` | Past observations and the outcomes of earlier decisions (lets the agent notice mismatch) |
| `propose_commit(plan_id, rationale)` | Submit to the decision gate |

All tool inputs/outputs are Pydantic models. The registry enforces call limits, the rollout budget, timeouts and isolation.

### 8.2 Planning loop

Explicit bounded loop (no framework required; LangGraph optional):
observe → forecast → propose 3–5 plans → simulate → compare → optionally revise once → commit.

- Structured outputs for plans and decisions.
- Invalid output ⇒ one bounded retry ⇒ deterministic fallback (the Variant C choice). Fallback rate is a reported metric.
- Record a concise decision rationale, tool calls and evidence references. Do not require or expose private chain-of-thought.
- The LLM recommends; code enforces hard constraints and computes all scores.

### 8.3 MCP server

- Built with the official MCP Python SDK; exposes the tools in §8.1 over stdio (local) and optionally Streamable HTTP.
- Wraps the same tool registry used by the in-process planner. **Parity test:** identical inputs through MCP and in-process give identical outputs.
- Experiments call tools in-process for speed; the MCP server is for interoperability and demos (e.g., connecting a desktop AI assistant to the city).
- Read-only tools are safe by default; `propose_commit` through MCP still passes the decision gate.

### 8.4 Model clients

- One OpenAI-compatible client interface, with three backends: **mock** (deterministic, for tests), **local** (open-weights model via Ollama or similar), **hosted** (one frontier API model).
- Exact model names and versions are chosen at the start of Phase 3 and recorded in `config/agent.yaml` and every result file.
- All LLM responses are cached by (prompt hash, model, params) for replay. Live hosted responses are not guaranteed deterministic.

### 8.5 Observability

- Instrument planner and tools with OpenTelemetry using the GenAI semantic conventions (`gen_ai.*` attributes): one trace per decision, spans for each LLM call and tool call, with token counts and latency.
- Export to local OTLP/JSONL; view in any open-source OTLP viewer (e.g., Jaeger or Arize Phoenix).
- The replay exporter reads traces to build the Agent Console, so what the website shows is exactly what ran.

## 9. Evaluation

### 9.1 Pre-registered primary analysis

- **Comparison:** Variant D vs Variant C.
- **Condition:** moderate mismatch, all four scenario families, held-out test seeds, 100-rollout budget per decision, local model.
- **Metric:** episode objective score (§9.2), paired by seed.
- **Report:** mean paired difference with 95% bootstrap confidence interval, and win/tie/loss counts.
- Everything else is secondary or exploratory and labelled as such.

### 9.2 Objective (lower is better)

Normalized per scenario family by the Variant A (rule controller) score on development seeds:

| Term | Weight |
|---|---|
| Unmet essential demand (ML) | 0.45 |
| Unmet discretionary demand (ML) | 0.15 |
| Total spending ($) | 0.20 |
| Severe shortage days (storage < 10% or any essential shortfall) | 0.15 |
| Satisfaction loss (1 − mean σ) | 0.05 |

Hard constraints (negative budget, capacity violation) are infeasible and never traded off. Weights and normalization constants are published with results.

### 9.3 Variants

| Variant | Decision method | v1? |
|---|---|---|
| A | Fixed rule-based controller (threshold restrictions + repair when affordable) | ✅ |
| B | LLM with observations and forecasts, **no** simulation tool | ✅ |
| C | Non-LLM search: successive halving over a discretized plan library under the same 100-rollout budget | ✅ |
| C* | Exhaustive search over the plan library (unbudgeted reference ceiling) | ✅ |
| D | LLM planning with counterfactual simulation | ✅ |
| E | D + persistent cross-episode memory | v2 |

Report LLM calls, tokens, wall-clock time and fallback rate separately from rollout counts.

### 9.4 Experiment grid

- Scenario families: drought, demand surge, pipe failure, combined.
- Mismatch levels: none, moderate, severe.
- Seeds: 10 development seeds per family for tuning; **30 held-out test seeds** per family × mismatch level for reporting. Never tune on test seeds.
- Multi-model sub-study: B and D with the hosted model on moderate mismatch, 20 seeds per family.
- Budget sweep (exploratory): D and C at 25 / 50 / 100 / 200 rollouts, moderate mismatch, 10 seeds per family.

### 9.5 Compute and cost estimate

- ~13 decisions per episode × ~5 LLM calls per decision ≈ **65 calls/episode**.
- Main grid, local model: 2 LLM variants × 4 families × 3 levels × 30 seeds = 720 episodes ≈ **47k calls**. At ~3 s/call ≈ 40 hours of runtime. Measure real latency in Phase 3 and reduce seeds if needed.
- Hosted sub-study: 160 episodes ≈ **10k calls**. Estimate cost from measured tokens before running.
- Simulation cost is negligible (§6).
- **No full experiment is launched without approval.** Provide the command, estimated runtime and estimated cost first.

### 9.6 Reporting

Paired differences with intervals, failure rates, fallback rates, and representative **unsuccessful** decisions alongside successes. Log model/version, prompts, config hashes and seeds for every run. Results are resumable (append-only JSONL keyed by run ID).

## 10. Web application (v1: 2D replay)

Static site that loads versioned replay JSON produced by the exporter.

**Pages**
- **World:** reservoir level, district supply vs demand, alerts, budget over the 90 days.
- **Timeline explorer:** branching tree per decision; side-by-side fan charts of the candidate futures; the chosen branch versus what actually happened.
- **Agent console:** tool calls, rationale, scores and rejected plans, built from traces.
- **Results:** variant comparison with confidence intervals, mismatch degradation, cost and latency, failure examples.

Always visually distinguish **actual simulated history** from **hypothetical branches**, and show uncertainty, rejected plans and failures.

**v2:** stylized 3D city (Three.js / React Three Fiber, low-poly assets with verified licenses or procedural geometry), and an optional FastAPI backend for live runs with rate limits. Never expose API keys in the browser.

## 11. Technology stack

| Layer | Technology |
|---|---|
| Simulation | Python 3.11+, dataclasses, NumPy |
| Validation & config | Pydantic v2, YAML |
| Agent | OpenAI-compatible client; explicit bounded tool loop |
| Tool protocol | Official MCP Python SDK |
| Local LLM | Ollama (or any OpenAI-compatible local server) |
| Observability | OpenTelemetry SDK, GenAI semantic conventions, OTLP/JSONL export |
| Persistence | JSONL; SQLite only if needed |
| Evaluation | pandas, SciPy (bootstrap), matplotlib |
| Quality | pytest, Hypothesis, pyright, ruff |
| CI | GitHub Actions |
| Frontend | React, TypeScript, Vite, a charting library (e.g., Recharts or visx) |
| Deployment | Static hosting (e.g., GitHub Pages) |

CPU-only, open-source dependencies. The mock client and fallback let the whole system run offline at no cost.

## 12. Repository structure

```text
butterfly/
  SPEC.md  CLAUDE.md  README.md
  config/            world.yaml  agent.yaml  scenarios.yaml  experiments.yaml
  simulation/        state.py  engine.py  actions.py  scenarios.py  forecast.py  mismatch.py
  counterfactual/    snapshots.py  branches.py  evaluate.py
  agents/            tools.py  planner.py  schemas.py  decision_gate.py  baselines.py  llm_clients.py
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
| 5 | 5.5–6.5 | Replay exporter + 2D website | Site loads real exported runs; displayed numbers match engine output (automated check) |
| 6 | 6.5–7 | Report, README, architecture diagram, demo video, post | Every claim traces to a result file; limitations documented |

**Go/no-go gates**
- **End of Phase 2 — decision relevance:** across development seeds, C* must select different best plans in different scenarios, and C must beat A on average. If not, retune dynamics/costs before building the agent.
- **End of Phase 3 — runtime:** measured calls/episode and seconds/call must make the Phase 4 grid feasible; otherwise reduce seeds and record the change before running.

**v2 extensions (after v1 is published)**
- 3D city view (~2 weeks).
- Variant E: persistent memory with a separately defined sequential-scenario protocol and no test leakage (~2 weeks).
- Learned surrogate: train a small neural model of the dynamics, let the agent plan with it, and measure the decision-quality cost (~1–2 weeks).
- Run the agent on an established water modelling tool (e.g., Pywr or WNTR) via an adapter to test generality (~2 weeks).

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

Working hook (fill with real numbers):
> I gave an AI agent the ability to simulate alternate futures before acting, then tested whether that actually helps. Here's when it beat plain search, and when it didn't.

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
