# BUTTERFLY

Counterfactual intelligence engine: an LLM planning agent for a simulated city water system.
`SPEC.md` is the source of truth; `CLAUDE.md` holds working rules.

**Status:** Phase 3b on branch `phase-3b` (spec v0.3.2): hosted LLM backend (Anthropic API, official `anthropic` SDK) behind the `LLMClient` interface, with structured outputs, prompt caching, real-token costing and a resumable per-run cost cap. Primary configuration: `claude-sonnet-5-5`, thinking off; `claude-haiku-5-5` is the secondary arm. Dev-seed pilots only; no test seeds used. Next: Phase 3c (MCP server and tracing). Phase 2 finding: a family-blind static rule (Variant A+: restriction 3 + emergency repair on failure) outperforms C* out of sample.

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
```

Layout: `config/` (YAML, units in comments) · `simulation/` (engine, actions, scenarios,
forecast, mismatch, observation, rollout, runner) · `agents/baselines.py` (Variant A) ·
`agents/planner.py`, `agents/prompts.py`, `agents/tools.py` (Variants B and D) ·
`agents/llm_clients.py`, `agents/anthropic_client.py`, `agents/costs.py` (LLM backends) ·
`tests/unit`, `tests/property`.
