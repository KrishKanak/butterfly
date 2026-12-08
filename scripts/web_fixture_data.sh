#!/usr/bin/env bash
# CI data for the site. No results, no API, no response cache:
# - Results page: SYNTHETIC analysis files (replay.fixture) -> bundle marked as a fixture.
# - Agent console: one dev-seed world run with the deterministic mock model with injected faults (A, A+, B, C, D),
#   exported by the real exporter and slimmed like the real export.
# Then the expected page text for the numbers-match checks.
set -euo pipefail
out="${1:-build/fixture}"
python -m replay.fixture --out "$out"
python -m experiments.run --run-id ci-faults --variants A A+ B C D --arms mock-faults --families drought \
  --seeds dev:1 --yes
python -m replay.export --run-id ci-faults --arm mock-faults --select fixed-rule --out "$out/full"
python -m replay.web --full "$out/full" --out web/public/data
args=(--primary "$out/primary.json" --confirm "$out/confirm.json" --secondary "$out/secondary.json"
      --levels "none=$out/levels-none.json" "severe=$out/levels-severe.json"
      --ledgers "$out/ledger-a.json" "$out/ledger-b.json")
python -m replay.bundle "${args[@]}" --fixture --out web/public/data
python -m replay.expected "${args[@]}" --index web/public/data/index.json \
  --out web/e2e/generated/expected-results.json --console-full "$out/full"
