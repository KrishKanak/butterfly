# CLAUDE.md — BUTTERFLY

BUTTERFLY is an LLM planning agent that manages a simulated city water system. Before acting, it snapshots the world, simulates candidate plans in isolated branches across many sampled futures, compares outcomes and commits one validated action. The project is also a controlled experiment comparing the agent against rule-based and search baselines.

**SPEC.md is the source of truth.** Read it at the start of every session. If this file and SPEC.md disagree, SPEC.md wins. Ask before deviating from it.

## How to work

- Work on **one phase at a time** (SPEC.md §13). Do not start the next phase until the current phase's acceptance checks pass.
- Start every session with a short plan: files to create or change, tests to write, open questions. Wait for approval before large changes.
- Make small, reviewable changes. Run the checks after each meaningful step, not only at the end.
- If something in the spec is ambiguous or seems wrong, say so and propose an option. Do not silently pick one.
- End every phase with: summary, test results, benchmark numbers (where relevant), deviations from spec, and next steps.

## Commands

```bash
pip install -e ".[dev]"     # install
ruff check . && ruff format --check .
pyright
pytest                      # all tests
pytest tests/property       # Hypothesis invariant tests
pytest tests/evals          # cached-response agent evals
```

Run `ruff`, `pyright` and `pytest` before every commit. Report failures; never skip or delete a failing test to make a run pass.

## Architecture rules (non-negotiable)

- **The authoritative world is the only source of truth.** Branches are isolated copies and must never mutate their parent.
- **Only the decision gate applies actions to the world**, after schema validation and hard-constraint checks in code.
- **The planner never sees hidden state.** No true parameters, hidden inflows or future disruptions in observations, tool outputs, the MCP server, logs shown to the agent, or prompts.
- **Rollouts use the agent's planning model**, which may differ from true dynamics (model mismatch, SPEC.md §6.3).
- **World randomness and forecast randomness use separate seed streams.** All plans in a decision share the same sampled futures.
- **One tool registry.** The in-process planner and the MCP server call the same implementations. Keep the parity test passing.
- **The LLM recommends; code decides feasibility and computes every score.** Generated code is never an action.
- Keep simulation, counterfactual, agents, telemetry, experiments and web separate. `simulation/` must not import from `agents/`.

## Code conventions

- Python 3.11+, full type hints, pyright clean. Pydantic v2 for all schemas, dataclasses for internal state.
- Every tunable number lives in `config/*.yaml` with its unit in a comment. No magic numbers in code.
- Units: water in megalitres (ML), money in dollars ($), time in days. Put units in variable names where helpful (`storage_ml`, `cost_usd`).
- Functions small and pure where possible. The engine step is deterministic given state, actions and seed.
- Use `numpy.random.Generator` with explicit seeds. Never use global random state.
- Docstrings on public functions; explain the *why*, not the obvious.

## Testing requirements

- Unit tests for every module.
- Hypothesis property tests for the invariants in SPEC.md §6.5: storage bounds, water conservation, budget never negative, essential demand served first, deterministic replay, parent isolation, no hidden-state leakage.
- Agent code is tested with the **mock** LLM client. Tests must never call a real model or the network.
- Agent evals in `tests/evals` run on cached responses only.

## LLMs, cost and experiments

- Use the mock client by default. Only use local or hosted models when asked.
- **Never launch an experiment beyond a smoke test without approval.** First give the exact command, number of episodes, estimated LLM calls, runtime and cost.
- Cache every LLM response by (prompt hash, model, params). Record model name and version, config hash and seeds in every result file.
- Do not change the objective, the weights, the primary analysis or the experiment grid without explicit approval.

## Never

- Commit secrets, `.env`, API keys, LLM caches containing sensitive data, or anything in `results/`.
- Expose API keys to the browser.
- Add dependencies outside SPEC.md §11 without explaining why.
- Invent, estimate or round up results in reports, README or posts. Every number must trace to a result file.
- Expose or require private chain-of-thought. Log concise rationales, tool calls and evidence instead.

## Scope guard

v1 only: simulator, branching, baselines A/C/C*, LLM variants B/D, MCP server, tracing, CI evals, experiments, 2D replay site. Do **not** build v2 items (3D city, memory/Variant E, learned surrogate, Pywr/WNTR adapters, traffic, power, multi-agent teams) unless explicitly asked.
