# BUTTERFLY

Counterfactual intelligence engine: an LLM planning agent for a simulated city water system.
`SPEC.md` is the source of truth; `CLAUDE.md` holds working rules.

**Status:** Phase 4 on branch `phase-4` (spec v0.4): experiment harness (`experiments/`: parallel, resumable, cost-capped runs with a per-episode time limit), the pre-registered primary analysis (`experiments/analysis.py`, committed before any test seed), explicit logged request attempts with a 45 s timeout, and CI evals on cached dev-seed responses. Phase 3c added the MCP server over stdio and OpenTelemetry tracing; Phase 3b the hosted backend (primary `claude-sonnet-5-5`, thinking off; secondary `claude-haiku-5-5`). Dev-seed pilots only; no test seeds used yet. Phase 2 finding: a family-blind static rule (Variant A+: restriction 3 + emergency repair on failure) outperforms C* out of sample.

Hosted runs need `ANTHROPIC_API_KEY` in the environment or in a git-ignored `.env` (see `.env.example`); the key is never printed or logged. Every hosted command prints a cost estimate and makes no calls without `--yes`.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pyright
pytest                                         # unit + Hypothesis invariants
pytest -m bench                                # opt-in speed check
OMP_NUM_THREADS=1 python -m benchmarks.bench_engine
python -m scripts.calibration_table            # back-of-envelope dynamics per family
python -m scripts.run_variant_a --seed 0       # Variant A on one seed per family
python -m scripts.decision_gate --label current  # Phase 2 decision-relevance gate (dev seeds; ~3 min)
python -m scripts.run_llm_smoke --dump D:drought:7  # Phase 3a: B and D with the mock LLM, one episode per family (~2 s)
pytest -m anthropic tests/integration/test_anthropic_live.py  # opt-in: one real Haiku call (needs the key; costs < $0.01)
python -m scripts.probe_hosted --arms sonnet-off haiku-off    # 10 fixed prompts per arm; add --yes to call the API
python -m scripts.run_hosted --run-id <id> --arms claude-sonnet-5-5 --cost-cap 5  # dev-seed episodes; add --yes
python -m scripts.run_llm_smoke --trace          # mock B/D episodes with spans in results/smoke_3a/traces.jsonl
python -m mcp_server --family drought --seed 0 --trace   # MCP server over stdio (dev seeds only)
python -m scripts.demo_mcp_episode --family drought --seed 0 --trace  # scripted client plays a full episode over stdio
python -m scripts.replay_hosted --run-id pilot-3b3 --variant D --trace results/replay_3c/x  # $0 cached replay + timing
python -m scripts.check_prompt_rounding --run-id pilot-3b3   # can 4-significant-digit prompts hide a difference? ($0)
pytest tests/evals                                    # agent evals on the committed cached responses ($0, no network)
python -m experiments.run --run-id smoke --variants A A+ B C D --arms mock --seeds dev:1-2  # mock grid slice (~30 s)
python -m experiments.run --run-id <id> --variants B D --arms claude-sonnet-5-5 --seeds dev:1-2 \
    --estimate-from results/hosted/pilot-3b3/episodes.jsonl --cost-cap 3   # prints the estimate; add --yes to run
python -m experiments.analysis results/experiments/<id>/episodes.jsonl --name <id> --seeds dev:1-2 \
    --arm claude-sonnet-5-5   # D vs C (dev seeds are labelled "not results"; test seeds need approval)
python -m experiments.confirm results/experiments/confirm-v04/episodes.jsonl --name confirm-v04 \
    --rows results/analysis/confirm-v04-rows.json   # pre-registered confirmatory run (SPEC §9.1b; confirmation seeds)
# EXPLORATORY (not pre-registered; hypotheses, not results): $0 cache-only replay, exact-match checked
python -m exploratory.replay --run-id <id> --families drought --variants A+ C D --out results/exploratory/<id>.json  # add --allow-test-seeds only with owner approval
python -m exploratory.findings --rows results/exploratory/<id>.json \
    --episodes results/experiments/<id>/episodes.jsonl --analysis results/analysis/<name>.json
# Phase 5 replay files for the site ($0, cache-only, exact-match checked; schema in replay/schema.py)
python -m replay.export --run-id pilot-4 --arm claude-sonnet-5-5 --episodes D:drought:1 --out results/replay/pilot-4
python -m replay.export --run-id grid-v04 --arm claude-sonnet-5-5 --select fixed-rule \
    --allow-test-seeds --out results/replay/grid-v04   # full files; per family: median / largest loss / largest win of D - C
python -m replay.web --full results/replay/grid-v04 --out web/public/data   # slim files the site loads (bands + 2 example paths per plan)
python -m experiments.secondary results/experiments/grid-v04/episodes.jsonl --name secondary-v04   # SECONDARY, descriptive
python -m experiments.analysis results/experiments/confirm-v04/episodes.jsonl --name levels-none-v04 \
    --mismatch none --seeds confirm   # primary method at another level (descriptive; also: severe)
python -m replay.bundle --out web/public/data   # results.json: every number with its source field, checked
python -m replay.report                          # docs/report.md from docs/report.template.md; fails on any number without a source
python -m replay.expected --out web/e2e/generated/expected-results.json \
    --console-full results/replay/grid-v04   # expected page text: Results (analysis files); World, Agent console,
                                             # Timeline explorer, city view and race (full exports)
```

The site (`web/`: React, TypeScript, Vite; static, reads only `web/public/data/`):

```bash
cd web && npm ci
npm run dev                                   # http://localhost:5173
npm run lint && npm run typecheck && npm test # ESLint (strict type-checked), tsc, Vitest
npm run e2e                                   # Playwright numbers-match checks (every page) on the production build
scripts/web_fixture_data.sh                   # (from the repo root) CI data: SYNTHETIC analysis files (labelled on the site) and one
                                              # dev-seed world run with the mock model and injected faults (one fallback, one retry)
```

Pages: **Results** (pre-registered and secondary results), **World** (`#world/<family>-<seed>-<variant>`: what actually
happened, day by day, with the hidden world data in a separate labelled panel) and **Agent console**
(`#console/<family>-<seed>-<B|D>`: tool calls, model calls, rationale, candidate plans), **Timeline explorer**
(`#timeline/<family>-<seed>-<C|D>/<decision day>/<day>[/unmet|/spend]`: each decision's simulated futures as fan charts
against the actual history), **City view** (`#city/<family>-<seed>-<variant>/<day>`) and **Planner race**
(`#race/<family>-<seed>/<day>`: A+, B, C and D on the same world with one shared day; replay only, nothing is simulated in
the browser). Every displayed number is compared in CI with its source. `docs/featured-examples.md` lists views chosen
for the write-up.

Layout: `config/` (YAML, units in comments) · `simulation/` (engine, actions, scenarios,
forecast, mismatch, observation, rollout, runner) · `agents/baselines.py` (Variant A) ·
`agents/planner.py`, `agents/prompts.py`, `agents/tools.py` (Variants B and D) ·
`agents/llm_clients.py`, `agents/anthropic_client.py`, `agents/costs.py` (LLM backends) ·
`agents/context.py` (per-decision registry builder shared by the planner and MCP) ·
`mcp_server/` (stdio MCP server and session) · `telemetry/tracing.py` (OpenTelemetry spans) ·
`experiments/` (harness, pre-registered analysis) · `exploratory/` (post-hoc analyses, labelled
exploratory) · `replay/` (replay schema, exporter, slim web files and results bundle for the site) · `tests/unit`, `tests/property`, `tests/integration`.

To connect an MCP host (e.g. a desktop AI assistant), register the command
`<repo>/.venv/bin/python -m mcp_server --family drought --seed 0` with the repository as its
working directory. The client sees only the seven §8.1 tools; the server logs decisions and the
outcome to `results/mcp/<timestamp>/`.
