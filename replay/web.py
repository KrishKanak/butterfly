"""Slim web files for the site (SPEC.md §10), built from a full replay export on disk.

A full export (``replay.export``) keeps every sample's whole hypothetical path; that is what the
exactness checks use, and it stays on disk. The site instead loads, one at a time, a slim file
per episode. In it each candidate plan carries per-day quantile bands across its samples
(storage, unmet essential demand, cumulative spend) and a few example paths: the samples with
the lowest indexes, which are the same forecast futures for every plan of the decision. A plan
with no more samples than that keeps all of them as examples and has no bands. Bands
are quantiles (numpy's default linear method) of the full export's per-sample paths, day by
day, rounded to the export's precision; ``tests/unit/test_replay_web.py`` recomputes them from
the full files. Everything outside ``decisions[].candidates`` is copied unchanged.

Writes ``<out>/episodes/<name>.json`` and ``<out>/index.json`` (the list the site loads first,
with the sha256 of each full file it came from).

    python -m replay.web --full results/replay/grid-v04 --out web/public/data
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from replay.schema import (
    Band,
    Bands,
    Candidate,
    Decision,
    ReplayEpisode,
    WebCandidate,
    WebDecision,
    WebEpisode,
    WebSample,
)
from simulation.config import ReplayConfig, load_experiments

MEDIAN = 0.5


def band_quantiles(rc: ReplayConfig) -> tuple[float, float, float]:
    lo, hi = rc.fan_quantiles
    return (lo, MEDIAN, hi)


def _band(paths: list[list[float]], qs: tuple[float, float, float], decimals: int) -> Band:
    arr = np.asarray(paths, dtype=float)  # samples x days
    lo, mid, hi = (np.round(np.quantile(arr, q, axis=0), decimals) for q in qs)
    return Band(lo=lo.tolist(), mid=mid.tolist(), hi=hi.tolist())


def slim_candidate(c: Candidate, rc: ReplayConfig) -> WebCandidate:
    if not c.samples:
        raise ValueError(f"plan {c.plan_id} has no samples")
    days = c.samples[0].days
    if any(s.days != days for s in c.samples):
        raise ValueError(f"plan {c.plan_id}: samples cover different days")
    if days != list(range(days[0], days[0] + len(days))):
        raise ValueError(f"plan {c.plan_id}: days are not consecutive")
    qs = band_quantiles(rc)
    samples = sorted(c.samples, key=lambda s: s.sample_index)
    return WebCandidate(
        plan_id=c.plan_id,
        chosen=c.chosen,
        n_samples=c.n_samples,
        mean_score=c.mean_score,
        p10_score=c.p10_score,
        p90_score=c.p90_score,
        first_day=days[0],
        bands=None
        if len(samples) <= rc.web_example_samples
        else Bands(
            storage_ml=_band([s.storage_ml for s in samples], qs, rc.ml_decimals),
            unmet_essential_ml=_band([s.unmet_essential_ml for s in samples], qs, rc.ml_decimals),
            spend_usd=_band([s.spend_usd for s in samples], qs, rc.usd_decimals),
        ),
        examples=[
            WebSample(
                sample_index=s.sample_index,
                score=s.score,
                storage_ml=s.storage_ml,
                unmet_essential_ml=s.unmet_essential_ml,
                spend_usd=s.spend_usd,
                handover_day=s.handover_day,
            )
            for s in samples[: rc.web_example_samples]
        ],
    )


def _slim_decision(d: Decision, rc: ReplayConfig) -> WebDecision:
    fields = d.model_dump(exclude={"candidates"})
    return WebDecision(**fields, candidates=[slim_candidate(c, rc) for c in d.candidates])


def slim_episode(full: ReplayEpisode, rc: ReplayConfig) -> WebEpisode:
    return WebEpisode(
        band_quantiles=band_quantiles(rc),
        meta=full.meta,
        actual=full.actual,
        decisions=[_slim_decision(d, rc) for d in full.decisions],
        agent=full.agent,
        hidden_truth=full.hidden_truth,
    )


def dumps(model: WebEpisode) -> bytes:
    return model.model_dump_json().encode()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--full", type=Path, required=True, help="a replay.export output directory")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rc = load_experiments().replay
    manifest: dict[str, Any] = json.loads((args.full / "index.json").read_text())
    slim: list[tuple[dict[str, Any], bytes, str]] = []
    for entry in manifest["episodes"]:
        raw = (args.full / entry["file"]).read_bytes()
        body = dumps(slim_episode(ReplayEpisode.model_validate_json(raw), rc))
        slim.append((entry, body, hashlib.sha256(raw).hexdigest()))  # all built before writing

    (args.out / "episodes").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for entry, body, sha in slim:
        (args.out / entry["file"]).write_bytes(body)
        rows.append(
            {
                **{k: entry[k] for k in ("file", "variant", "family", "seed", "roles")},
                "bytes": len(body),
                "gzip_bytes": len(gzip.compress(body, mtime=0)),
                "full_sha256": sha,
            }
        )
    index = {
        **{k: v for k, v in manifest.items() if k != "episodes"},
        "web_version": WebEpisode.model_fields["web_version"].default,
        "band_quantiles": band_quantiles(rc),
        "full_export": str(args.full),
        "episodes": rows,
    }
    (args.out / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    raw_total = sum(r["bytes"] for r in rows)
    gz_total = sum(r["gzip_bytes"] for r in rows)
    print(
        f"{len(rows)} slim episodes in {args.out}: {raw_total / 1e6:.2f} MB raw, "
        f"{gz_total / 1e6:.2f} MB gzipped"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
