# BUTTERFLY

Counterfactual intelligence engine: an LLM planning agent for a simulated city water system.
`SPEC.md` is the source of truth; `CLAUDE.md` holds working rules.

**Status:** Phase 3c on branch `phase-3c` (spec v0.3.3): MCP server over stdio sharing the one tool registry (`mcp_server/`), a two-layer MCP parity test, and OpenTelemetry tracing (one trace per decision; `telemetry/`). Phase 3b added the hosted LLM backend (Anthropic API): primary configuration `claude-sonnet-5-5`, thinking off; `claude-haiku-5-5` is the secondary arm. Dev-seed pilots only; no test seeds used. Next: Phase 4 (experiment harness). Phase 2 finding: a family-blind static rule (Variant A+: restriction 3 + emergency repair on failure) outperforms C* out of sample.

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
```

Layout: `config/` (YAML, units in comments) · `simulation/` (engine, actions, scenarios,
forecast, mismatch, observation, rollout, runner) · `agents/baselines.py` (Variant A) ·
`agents/planner.py`, `agents/prompts.py`, `agents/tools.py` (Variants B and D) ·
`agents/llm_clients.py`, `agents/anthropic_client.py`, `agents/costs.py` (LLM backends) ·
`agents/context.py` (per-decision registry builder shared by the planner and MCP) ·
`mcp_server/` (stdio MCP server and session) · `telemetry/tracing.py` (OpenTelemetry spans) ·
`tests/unit`, `tests/property`, `tests/integration`.

To connect an MCP host (e.g. a desktop AI assistant), register the command
`<repo>/.venv/bin/python -m mcp_server --family drought --seed 0` with the repository as its
working directory. The client sees only the seven §8.1 tools; the server logs decisions and the
outcome to `results/mcp/<timestamp>/`.
