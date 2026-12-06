"""Build the CI eval fixture (tests/evals/fixtures): the cached responses of a few recorded
dev-seed hosted episodes, and what those episodes must reproduce. $0, no API calls.

The fixture holds only what the response cache holds: reply text (schema-valid JSON plans
and short rationales), token counts and hashes. No prompt text, no thinking, no key.

    python -m scripts.make_eval_fixture --run-id pilot-3b3
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from agents.llm_clients import LLMRequest, ResponseCache
from scripts.hosted_common import REPO
from scripts.replay_hosted import episodes, replay, select

FIXTURE_DIR = REPO / "tests" / "evals" / "fixtures"
# (arm, variant, family, seed): one B and one D episode of the primary model, dev seed 0.
DEFAULT_EPISODES = (
    ("claude-sonnet-5-5", "B", "drought", 0),
    ("claude-sonnet-5-5", "D", "pipe_failure", 0),
)


class RecordingCache(ResponseCache):
    """A read-only view of the run's cache that remembers which entries were used."""

    def __init__(self, inner: ResponseCache) -> None:
        super().__init__(None)
        self._inner = inner
        self.used: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        hit = self._inner.get(key)
        if hit is not None:
            self.used[key] = hit
        return hit

    def put(self, key: str, request: LLMRequest, response: Any) -> None:
        raise AssertionError("the eval fixture is built from cached responses only")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="pilot-3b3")
    args = ap.parse_args()
    recorded = episodes(args.run_id)
    used: dict[str, dict[str, Any]] = {}
    expected: list[dict[str, Any]] = []
    for arm, variant, family, seed in DEFAULT_EPISODES:
        (entry,) = select(recorded, arm, variant, family, seed)
        cache = RecordingCache(ResponseCache(REPO / ".cache" / "llm_responses.jsonl"))
        rep = replay(entry, cache=cache)
        used.update(cache.used)
        expected.append(
            {
                "arm": arm,
                "variant": variant,
                "family": family,
                "mismatch": entry["mismatch"],
                "seed": seed,
                "agent_config_hash": entry["agent_config_hash"],
                "config_hash": entry["config_hash"],
                "raw_score": rep.score,
                "actions": [r.actions for r in rep.policy.records],
                "llm_calls": sum(len(r.llm_calls) for r in rep.policy.records),
            }
        )
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    with (FIXTURE_DIR / "responses.jsonl").open("w") as fh:
        for key in sorted(used):
            fh.write(json.dumps(used[key], sort_keys=True) + "\n")
    (FIXTURE_DIR / "expected.json").write_text(
        json.dumps({"run_id": args.run_id, "episodes": expected}, indent=1) + "\n"
    )
    size = sum(p.stat().st_size for p in FIXTURE_DIR.iterdir())
    print(f"{len(used)} cached responses, {len(expected)} episodes, {size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
