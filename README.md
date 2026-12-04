# BUTTERFLY

Counterfactual intelligence engine: an LLM planning agent for a simulated city water system.
`SPEC.md` is the source of truth; `CLAUDE.md` holds working rules.

**Status:** Phase 3a in progress on branch `phase-3a` (spec v0.3.1): tool registry, mock LLM client, planner loop for Variants B and D, decision gate, bounded retry and A+ fallback. No real LLM calls yet (local model in 3b; MCP server and tracing in 3b/3c). Phase 2 finding: a family-blind static rule (Variant A+: restriction 3 + emergency repair on failure) outperforms C* out of sample.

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
```

Layout: `config/` (YAML, units in comments) · `simulation/` (engine, actions, scenarios,
forecast, mismatch, observation, rollout, runner) · `agents/baselines.py` (Variant A) ·
`tests/unit`, `tests/property`.
