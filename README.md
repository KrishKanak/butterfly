# BUTTERFLY

Counterfactual intelligence engine: an LLM planning agent for a simulated city water system.
`SPEC.md` is the source of truth; `CLAUDE.md` holds working rules.

**Status:** Phase 2 complete (spec v0.3). Decision-relevance gate passed; finding: a family-blind static rule (Variant A+: restriction 3 + emergency repair on failure) outperforms C* out of sample. Next: Phase 3.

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
```

Layout: `config/` (YAML, units in comments) · `simulation/` (engine, actions, scenarios,
forecast, mismatch, observation, rollout, runner) · `agents/baselines.py` (Variant A) ·
`tests/unit`, `tests/property`.
