<!--
  The README's "Finding" section. Rendered into README.md between the finding:begin/end markers
  by `python -m replay.report`; every number is a double-brace placeholder (see replay/report.py).
-->
## The finding

I gave an LLM agent the ability to simulate alternate futures before acting, then ran a pre-registered test of whether that helps.

- **Simulation helps the LLM a lot.** Claude Sonnet 5.5 with the simulation tool (D) scored {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/mean_diff|diff}} {{ci:b:/secondary/comparisons/@id=primary_D-primary_B/overall}} against the same model without it (B), better in {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/wins}} of {{b:/secondary/comparisons/@id=primary_D-primary_B/overall/n}} matched worlds *(secondary, not pre-registered)*.
- **It did not beat plain search.** In the pre-registered primary comparison against a non-LLM search (C) with the same budget of {{b:/primary/rollout_budget}} rollouts (simulated futures) per decision, D − C = {{b:/primary/overall/mean_diff|diff}}, {{cfg:experiments:analysis.ci_level|pctint}} interval {{ci:b:/primary/overall}} over {{b:/primary/overall/n}} matched worlds: no difference detected.
- **A fixed rule beat both on demand surges.** A static, family-blind rule (A+) beat both C and D on demand surges at mismatch none and severe, in all four pre-registered confirmatory tests (Holm-adjusted p ≤ {{max(b:/confirm/hypotheses/@number=3/holm_adjusted_p, b:/confirm/hypotheses/@number=4/holm_adjusted_p, b:/confirm/hypotheses/@number=5/holm_adjusted_p, b:/confirm/hypotheses/@number=6/holm_adjusted_p)|p}}).

Scores are normalized so that the rule-based controller A scores `1.0` on development seeds; lower is better, and a negative difference means the first variant did better. Full results, limitations and every source file: [docs/report.md](docs/report.md).
