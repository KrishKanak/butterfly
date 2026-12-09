<!--
  Template for docs/report.md. Do not edit docs/report.md by hand: run `python -m replay.report`.
  Every number is a double-brace placeholder (see replay/report.py); rendering fails on any
  number typed into the prose. Scores: lower is better; differences are first - second on
  A-normalized scores, so a negative difference means the first variant did better.
-->
# BUTTERFLY: does simulating futures help an LLM planner?

BUTTERFLY is an LLM agent that runs a simulated city water system through droughts, demand surges and pipe failures. Before each decision it can copy the world, simulate candidate plans across sampled futures in isolated branches, compare them, and commit one validated action. The project is a controlled, pre-registered test of whether that simulation step helps, compared with rule-based controllers and a plain (non-LLM) search under the same simulation budget.

## The finding

- **Simulation helps the LLM a lot.** With the simulation tool (D), Claude Sonnet 5.5 scored {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/mean_diff|diff}} {{ci:b:/secondary/comparisons/@id=primary_D-primary_B/overall}} relative to the same model without it (B, interval in brackets), and was better on {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/wins}} of {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/n}} matched worlds *(secondary, not pre-registered)*.
- **It did not beat plain search.** The pre-registered primary comparison, D against a non-LLM search (C) on the same rollout budget, found no difference: D − C = {{b:/primary/overall/mean_diff|diff}}, {{cfg:experiments:analysis.ci_level|pctint}} interval {{ci:b:/primary/overall}} over {{b:/primary/overall/n}} matched worlds. The interval contains zero.
- **A static rule beat both on demand surges.** A fixed, family-blind rule (A+) beat both C and D in the demand-surge family at mismatch none and severe; all four of those pre-registered hypotheses held after Holm correction (adjusted p ≤ {{max(b:/confirm/hypotheses/@number=3/holm_adjusted_p, b:/confirm/hypotheses/@number=4/holm_adjusted_p, b:/confirm/hypotheses/@number=5/holm_adjusted_p, b:/confirm/hypotheses/@number=6/holm_adjusted_p)|p}}).

A negative result is a valid result (SPEC §2): the LLM planner with simulation is about as good as search, not better.

## Design

**World.** A simulated city water system (reservoir, four districts including one with a hospital, leaks, imports, repairs and a budget), stepped one day at a time for {{cfg:world:episode_days}} days. Four scenario families: drought, demand surge, pipe failure and a combination. The planner sees observations and noisy forecasts, never the true parameters or the hidden future.

**Model mismatch.** Plans are simulated on the agent's *planning model*, which differs from the true dynamics by a seeded amount (none, moderate or severe). A plan that looks good in simulation can still fail in the real world.

**Variants** (SPEC §9.3):

| Variant | Decision method |
|---|---|
| A | Fixed rule-based controller (the normalization reference) |
| A+ | Static rule: the highest restriction level always, plus the emergency repair once a failure unlocks it |
| B | LLM with observations and forecasts, no simulation tool |
| C | Non-LLM search: successive halving over a plan library, same rollout budget as D |
| D | LLM planner with counterfactual simulation |

**Score.** A weighted sum of unmet essential demand, discretionary shortfall, spending, severe-shortage days, satisfaction loss and a terminal reserve deficit (lower is better), divided by Variant A's mean on the development seeds for the same family (A ≈ `1.0`). Both C and D get {{b:/primary/rollout_budget}} rollouts per decision.

**Pre-registration.** The primary analysis was committed and tagged before any held-out episode ran, and the confirmatory hypotheses before any episode at mismatch none or severe. Every held-out result line records the commit that produced it, from a clean tree:

| Tag | Date | What it fixed |
|---|---|---|
| `prereg-v04` | {{git:date:prereg-v04}} | Primary analysis (SPEC §9.1): D vs C, moderate mismatch, held-out test seeds {{seeds:test}}, paired, stratified bootstrap |
| `prereg-v04.1` | {{git:date:prereg-v04.1}} | Transport-only amendment made during run A, before any analysis: network and server failures stop the run instead of becoming fallbacks, and affected episodes are re-run |
| `prereg-v04.2` | {{git:date:prereg-v04.2}} | Confirmatory hypotheses H1–H6 on fresh confirmation seeds {{seeds:confirm}}, written before any episode at mismatch none or severe |

The H1–H6 hypotheses came from an exploratory look at run A; they were then tested on seeds that had never been used.

**Statistics.** Paired by world (D and C play the identical world). The interval is a {{cfg:experiments:analysis.ci_level|pctint}} percentile bootstrap with {{cfg:experiments:analysis.bootstrap_resamples}} resamples, stratified by family. Win/tie/loss counts use raw scores; a tie means exactly equal.

## Primary result (pre-registered)

Claude Sonnet 5.5 (`{{b:/primary/arm}}`, thinking off), moderate mismatch, held-out test seeds:

| | D − C | Interval | D wins / ties / losses |
|---|---|---|---|
| **All families** | **{{b:/primary/overall/mean_diff|diff}}** | **{{ci:b:/primary/overall}}** | **{{wtl:b:/primary/overall}}** |
| Drought | {{b:/primary/per_family/drought/D_vs_C/mean_diff|diff}} | {{ci:b:/primary/per_family/drought/D_vs_C}} | {{wtl:b:/primary/per_family/drought/D_vs_C}} |
| Demand surge | {{b:/primary/per_family/demand_surge/D_vs_C/mean_diff|diff}} | {{ci:b:/primary/per_family/demand_surge/D_vs_C}} | {{wtl:b:/primary/per_family/demand_surge/D_vs_C}} |
| Pipe failure | {{b:/primary/per_family/pipe_failure/D_vs_C/mean_diff|diff}} | {{ci:b:/primary/per_family/pipe_failure/D_vs_C}} | {{wtl:b:/primary/per_family/pipe_failure/D_vs_C}} |
| Combined | {{b:/primary/per_family/combined/D_vs_C/mean_diff|diff}} | {{ci:b:/primary/per_family/combined/D_vs_C}} | {{wtl:b:/primary/per_family/combined/D_vs_C}} |

The overall interval contains zero: **no difference between D and C was detected.** Per-family rows are reported alongside, not tested. Drought is the only family whose interval excludes zero, with D worse.

Normalized mean scores (A = `1.0`; lower is better), with the static rule A+ alongside:

| Family | D | C | A+ |
|---|---|---|---|
| Drought | {{b:/primary/per_family/drought/normalized_mean/D|norm}} | {{b:/primary/per_family/drought/normalized_mean/C|norm}} | {{b:/primary/per_family/drought/normalized_mean/A+|norm}} |
| Demand surge | {{b:/primary/per_family/demand_surge/normalized_mean/D|norm}} | {{b:/primary/per_family/demand_surge/normalized_mean/C|norm}} | {{b:/primary/per_family/demand_surge/normalized_mean/A+|norm}} |
| Pipe failure | {{b:/primary/per_family/pipe_failure/normalized_mean/D|norm}} | {{b:/primary/per_family/pipe_failure/normalized_mean/C|norm}} | {{b:/primary/per_family/pipe_failure/normalized_mean/A+|norm}} |
| Combined | {{b:/primary/per_family/combined/normalized_mean/D|norm}} | {{b:/primary/per_family/combined/normalized_mean/C|norm}} | {{b:/primary/per_family/combined/normalized_mean/A+|norm}} |

Timed-out D episodes: {{sum(b:/primary/per_family/drought/timed_out, b:/primary/per_family/demand_surge/timed_out, b:/primary/per_family/pipe_failure/timed_out, b:/primary/per_family/combined/timed_out)}}, so the pre-registered sensitivity analysis equals the main result. Result lines came from two commits, both from a clean tree: `93136473` ({{b:/primary/code_versions/@git_commit=93136473e63da59b03aecf4d206a03e6a0430a8c/lines}} lines) and `6a857901` ({{b:/primary/code_versions/@git_commit=6a857901c5e2c0d26beac00de3c44376c8bd4ff3/lines}} lines, written after the transport amendment).

## Confirmatory tests (pre-registered, Holm-corrected)

Fresh confirmation seeds {{seeds:confirm}}, Claude Sonnet 5.5, family-wise α = {{b:/confirm/alpha|plain}}. One-sided bootstrap p-values, Holm–Bonferroni across H1–H6.

| # | Hypothesis | Level | Mean difference | Interval | Holm p | Result |
|---|---|---|---|---|---|---|
| H1 | D worse than C in drought | none | {{b:/confirm/hypotheses/@number=1/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=1}} | {{b:/confirm/hypotheses/@number=1/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=1/supported|verdict}} |
| H2 | D worse than C in drought | severe | {{b:/confirm/hypotheses/@number=2/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=2}} | {{b:/confirm/hypotheses/@number=2/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=2/supported|verdict}} |
| H3 | A+ better than C in demand surge | none | {{b:/confirm/hypotheses/@number=3/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=3}} | {{b:/confirm/hypotheses/@number=3/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=3/supported|verdict}} |
| H4 | A+ better than D in demand surge | none | {{b:/confirm/hypotheses/@number=4/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=4}} | {{b:/confirm/hypotheses/@number=4/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=4/supported|verdict}} |
| H5 | A+ better than C in demand surge | severe | {{b:/confirm/hypotheses/@number=5/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=5}} | {{b:/confirm/hypotheses/@number=5/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=5/supported|verdict}} |
| H6 | A+ better than D in demand surge | severe | {{b:/confirm/hypotheses/@number=6/mean_diff|diff}} | {{ci:b:/confirm/hypotheses/@number=6}} | {{b:/confirm/hypotheses/@number=6/holm_adjusted_p|p}} | {{b:/confirm/hypotheses/@number=6/supported|verdict}} |

H2 is **not supported**: at severe mismatch the drought difference was not detected. This is not evidence that there is no difference.

**Mechanism checks** (pre-specified, descriptive, outside the Holm family):

- **M1, drought spend.** D spent more than C: {{b:/confirm/M1/none/mean_spend_diff_usd|musd}} per episode at none (interval {{ci:b:/confirm/M1/none|musd}}) and {{b:/confirm/M1/severe/mean_spend_diff_usd|musd}} at severe.
- **M2, demand surge.** Mean restriction level before the true surge onset: at none A+ {{b:/confirm/M2/none/mean_restriction_before_surge/A+|norm}}, C {{b:/confirm/M2/none/mean_restriction_before_surge/C|norm}}, D {{b:/confirm/M2/none/mean_restriction_before_surge/D|norm}}; at severe A+ {{b:/confirm/M2/severe/mean_restriction_before_surge/A+|norm}}, C {{b:/confirm/M2/severe/mean_restriction_before_surge/C|norm}}, D {{b:/confirm/M2/severe/mean_restriction_before_surge/D|norm}}. The static rule restricts earliest, D latest.
- **M3, all families.** C beat D in {{b:/confirm/M3/none/c_wins}} pairs and D beat C in {{b:/confirm/M3/none/d_wins}} at none (sign test p = {{b:/confirm/M3/none/p_one_sided|p}}); {{b:/confirm/M3/severe/c_wins}} against {{b:/confirm/M3/severe/d_wins}} at severe (p = {{b:/confirm/M3/severe/p_one_sided|p}}). Run A's lopsided win/loss count did not replicate. SPEC set no threshold for M3, so this is descriptive.

D fallback decisions in the confirmation run: {{b:/confirm/d_fallback_decisions/none}} at none, {{b:/confirm/d_fallback_decisions/severe}} at severe.

## Secondary results (not pre-registered, no multiplicity correction)

| Comparison | Difference | Interval | First wins / ties / losses |
|---|---|---|---|
| Sonnet D − Sonnet B (does simulation help?) | {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=primary_D-primary_B/overall}} | {{wtl:b:/secondary/comparisons/@id=primary_D-primary_B/overall}} |
| Sonnet B − C (LLM without simulation vs search) | {{b:/secondary/comparisons/@id=primary_B-C/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=primary_B-C/overall}} | {{wtl:b:/secondary/comparisons/@id=primary_B-C/overall}} |
| Haiku D − Haiku B ¹ | {{b:/secondary/comparisons/@id=secondary_D-secondary_B/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=secondary_D-secondary_B/overall}} | {{wtl:b:/secondary/comparisons/@id=secondary_D-secondary_B/overall}} |
| Haiku D − Sonnet B ¹ | {{b:/secondary/comparisons/@id=secondary_D-primary_B/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=secondary_D-primary_B/overall}} | {{wtl:b:/secondary/comparisons/@id=secondary_D-primary_B/overall}} |
| Haiku D − C ¹ | {{b:/secondary/comparisons/@id=secondary_D-C/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=secondary_D-C/overall}} | {{wtl:b:/secondary/comparisons/@id=secondary_D-C/overall}} |
| Haiku D − Sonnet D ¹ | {{b:/secondary/comparisons/@id=secondary_D-primary_D/overall/mean_diff|diff}} | {{ci:b:/secondary/comparisons/@id=secondary_D-primary_D/overall}} | {{wtl:b:/secondary/comparisons/@id=secondary_D-primary_D/overall}} |

¹ **Haiku fallback caveat.** Haiku D fell back to the static rule A+ on {{b:/secondary/comparisons/@id=secondary_D-secondary_B/x_fallback_decisions}} of {{b:/secondary/comparisons/@id=secondary_D-secondary_B/x_decisions}} decisions ({{ratio(b:/secondary/comparisons/@id=secondary_D-secondary_B/x_fallback_decisions, b:/secondary/comparisons/@id=secondary_D-secondary_B/x_decisions)|pct}}) and Haiku B on {{b:/secondary/comparisons/@id=secondary_D-secondary_B/y_fallback_decisions}} of {{b:/secondary/comparisons/@id=secondary_D-secondary_B/y_decisions}}. {{fallbacks:grid-v04:claude-haiku-5-5:invalid output}} of those {{fallbacks:grid-v04:claude-haiku-5-5}} fallbacks followed invalid replies, most often a proposed plan that failed the feasibility check. Some of Haiku D's result is therefore A+'s. Haiku ran on {{b:/secondary/comparisons/@id=secondary_D-secondary_B/overall/n}} worlds, the first {{cfg:experiments:grid.secondary_seeds_per_family}} test seeds per family.

**D − C at other mismatch levels** (primary method, descriptive). *Seed-set caveat: moderate used the test seeds, none and severe the confirmation seeds, so a change between levels mixes the mismatch effect with a change of worlds.*

| Level | Seeds | D − C | Interval | D wins / ties / losses |
|---|---|---|---|---|
| none | confirmation | {{b:/levels/none/overall/mean_diff|diff}} | {{ci:b:/levels/none/overall}} | {{wtl:b:/levels/none/overall}} |
| moderate | test | {{b:/primary/overall/mean_diff|diff}} | {{ci:b:/primary/overall}} | {{wtl:b:/primary/overall}} |
| severe | confirmation | {{b:/levels/severe/overall/mean_diff|diff}} | {{ci:b:/levels/severe/overall}} | {{wtl:b:/levels/severe/overall}} |

**More futures?** The budget sweep was dropped before any sweep data existed: at a budget of {{b:/primary/rollout_budget}}, Sonnet D never used more than {{maxrollouts:grid-v04:claude-sonnet-5-5}} rollouts per decision (SPEC §9.4), so a larger budget could not change its behaviour. Whether fewer futures hurt D is left for v2.

## Cost

Spend is computed from the API's reported token usage and published prices (`config/agent.yaml`), not read from an invoice.

| Run | What | Hosted episodes | Billed |
|---|---|---|---|
| `pilot-3b`, `pilot-3b3` | Phase 3b pilots (development seeds) | {{sum(hosted:pilot-3b, hosted:pilot-3b3)}} | {{sum(ledger:pilot-3b, ledger:pilot-3b3)|usd}} |
| `probe_3b` | Phase 3b request probes (single calls, no episodes) | — | {{sum(json:results/probe_3b/probe_20261205T004959Z.json#/spent_usd, json:results/probe_3b/probe_20261205T005834Z.json#/spent_usd, json:results/probe_3b/probe_20261205T021405Z.json#/spent_usd)|usd}} |
| `pilot-4` | Cost estimation (development seeds) | {{hosted:pilot-4}} | {{ledger:pilot-4|usd}} |
| `grid-v04` | Primary run, B, Haiku arm | {{sum(hosted:grid-v04, hosted:grid-v04-archived)}} ² | {{b:/spend/@run_id=grid-v04/billed_usd|usd}} ³ |
| `confirm-v04` | Confirmatory run | {{hosted:confirm-v04}} | {{b:/spend/@run_id=confirm-v04/billed_usd|usd}} |
| **All** | | **{{sum(hosted:pilot-3b, hosted:pilot-3b3, hosted:pilot-4, hosted:grid-v04, hosted:grid-v04-archived, hosted:confirm-v04)}}** | **{{sum(json:results/probe_3b/probe_20261205T004959Z.json#/spent_usd, json:results/probe_3b/probe_20261205T005834Z.json#/spent_usd, json:results/probe_3b/probe_20261205T021405Z.json#/spent_usd, ledger:pilot-3b, ledger:pilot-3b3, ledger:pilot-4, b:/spend/@run_id=grid-v04/billed_usd, b:/spend/@run_id=confirm-v04/billed_usd)|usd}}** |

² Includes the {{hosted:grid-v04-archived}} D episodes re-run after a network outage; their first results are archived and never scored (SPEC §9.1).
³ The run's ledger shows {{b:/spend/@run_id=grid-v04/ledger_total_usd|usd}}: {{b:/spend/@run_id=grid-v04/unconfirmed_usd|usd}} of worst-case reservations for calls cut off during the outage was never confirmed as billed and is left out.

Per episode, Sonnet D cost {{min(b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=drought/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=demand_surge/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=pipe_failure/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=combined/cost_usd_per_episode)|usd}} to {{max(b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=drought/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=demand_surge/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=pipe_failure/cost_usd_per_episode, b:/secondary/llm_rates/@arm=claude-sonnet-5-5@variant=D@family=combined/cost_usd_per_episode)|usd}} on average, depending on the family; A, A+ and C make no API calls.

## Limitations

- **One simulated city.** All results come from one custom simulator with synthetic scenarios and synthetic model mismatch. They say nothing direct about real water systems or other domains.
- **Sample size.** Families of {{b:/primary/per_family/drought/pairs}} worlds leave wide intervals where outcomes are heavy-tailed (pipe failure, combined), so differences there may be missed.
- **Mismatch levels are on different seed sets** (test seeds at moderate, confirmation seeds at none and severe), so comparisons between levels mix two effects.
- **B was run only at moderate mismatch**, so the D − B comparison does not extend to none or severe.
- **The budget sweep was dropped**, so whether fewer simulated futures hurt D is untested.
- **Haiku's fallbacks** to A+ make part of its result the static rule's.
- **Repair valuation.** Repairs are charged in full but only their benefit within the episode counts, which likely undervalues them and is one reason the no-repair rule A+ does well (SPEC §9.7).
- **Observed demand under shortfall is a lower bound**, so forecasts can understate a surge while supply binds.
- **Costs are computed**, from reported tokens and list prices.
- **Single prompts and settings.** One prompt version and thinking off were fixed after the pilots; other prompts or settings could do better or worse.

## Deviations from the plan

All approved by the project owner and recorded in the SPEC changelog:

- Transport stop rules and the re-run rule for backend-error fallbacks (v0.4.1); the {{hosted:grid-v04-archived}} affected D episodes were archived and re-run.
- Mismatch none and severe moved to fresh confirmation seeds with pre-registered hypotheses (v0.4.2); B not run at those levels.
- Budget sweep dropped (v0.4.2).
- Site additions: city view and planner race (v0.5); a live in-browser "what-if" mode is recorded as a v2 extension.

## Reproduce

Analyses read only result files and make no API calls; the experiment runs need an API key and cost money (above). The commands that ran each experiment are in SPEC §9.1b and the README. Every page of the replay site is checked against the engine's exports.

```bash
pip install -e ".[dev]"
pytest
python -m experiments.analysis results/experiments/grid-v04/episodes.jsonl --name primary-v04
python -m exploratory.replay --run-id confirm-v04 --families drought demand_surge \
    --variants A+ C D --allow-test-seeds --out results/analysis/confirm-v04-rows.json
python -m experiments.confirm results/experiments/confirm-v04/episodes.jsonl \
    --name confirm-v04 --rows results/analysis/confirm-v04-rows.json
python -m experiments.analysis results/experiments/confirm-v04/episodes.jsonl \
    --name levels-none-v04 --mismatch none --seeds confirm     # and severe
python -m experiments.secondary results/experiments/grid-v04/episodes.jsonl --name secondary-v04
python -m replay.bundle --out web/public/data
python -m replay.report
```

Featured decisions to look at in the replay site: [docs/featured-examples.md](featured-examples.md).
