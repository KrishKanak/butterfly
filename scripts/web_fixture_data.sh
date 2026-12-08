#!/usr/bin/env bash
# CI data for the site: SYNTHETIC analysis files (replay.fixture), the results bundle marked as a
# fixture, and the expected page text for the numbers-match check. No results, no API, no cache.
set -euo pipefail
out="${1:-build/fixture}"
python -m replay.fixture --out "$out"
args=(--primary "$out/primary.json" --confirm "$out/confirm.json" --secondary "$out/secondary.json"
      --levels "none=$out/levels-none.json" "severe=$out/levels-severe.json"
      --ledgers "$out/ledger-a.json" "$out/ledger-b.json")
python -m replay.bundle "${args[@]}" --fixture --out web/public/data
python -m replay.expected "${args[@]}" --index "$out/no-index.json" \
  --out web/e2e/generated/expected-results.json
