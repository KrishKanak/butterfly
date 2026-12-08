"""Slim web files (replay/web.py): bands recomputed from the full export's recorded paths."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from replay.schema import Candidate, ReplayEpisode, SampleFuture, WebEpisode
from replay.web import main as web_main
from replay.web import slim_candidate, slim_episode
from simulation.config import AgentConfig, ExperimentsConfig, ScenariosConfig, WorldConfig
from tests.unit.test_replay_export import _export, recorded  # pyright: ignore[reportPrivateUsage]

__all__ = ["recorded"]  # the module-scoped fixture, shared with the exporter tests


@pytest.fixture(scope="module")
def full(
    recorded: dict[str, dict[str, Any]],
    world_cfg: WorldConfig,
    scenarios_cfg: ScenariosConfig,
    agent_cfg: AgentConfig,
    experiments_cfg: ExperimentsConfig,
) -> dict[str, ReplayEpisode]:
    return {
        v: _export(e, world_cfg, scenarios_cfg, agent_cfg, experiments_cfg)
        for v, e in recorded.items()
    }


def _linear_quantile(values: list[float], q: float) -> float:
    """Written out (not numpy): sort, then interpolate between the two nearest ranks."""
    a = sorted(values)
    pos = q * (len(a) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def test_bands_match_the_full_exports_paths(
    full: dict[str, ReplayEpisode], experiments_cfg: ExperimentsConfig
) -> None:
    rc = experiments_cfg.replay
    checked = 0
    for v in ("C", "D"):
        web = slim_episode(full[v], rc)
        assert web.band_quantiles == (rc.fan_quantiles[0], 0.5, rc.fan_quantiles[1])
        for fd, wd in zip(full[v].decisions, web.decisions, strict=True):
            for fc, wc in zip(fd.candidates, wd.candidates, strict=True):
                assert wc.plan_id == fc.plan_id and wc.first_day == fd.day
                if wc.bands is None:
                    continue
                for metric, decimals in (
                    ("storage_ml", rc.ml_decimals),
                    ("unmet_essential_ml", rc.ml_decimals),
                    ("spend_usd", rc.usd_decimals),
                ):
                    band = getattr(wc.bands, metric)
                    paths = [getattr(s, metric) for s in fc.samples]
                    for name, q in zip(("lo", "mid", "hi"), web.band_quantiles, strict=True):
                        got = getattr(band, name)
                        want = [
                            _linear_quantile([p[i] for p in paths], q) for i in range(len(paths[0]))
                        ]
                        assert len(got) == len(want) == len(fc.samples[0].days)
                        tol = 0.5 * 10**-decimals + 1e-9  # rounding to the export precision
                        assert all(abs(g - w) <= tol for g, w in zip(got, want, strict=True))
                        # Values sit on the display grid (ties may round either way).
                        assert all(round(g, decimals) == g for g in got)
                    assert all(
                        a <= b <= c for a, b, c in zip(band.lo, band.mid, band.hi, strict=True)
                    )
                    checked += 1
    assert checked > 0


def test_examples_are_the_lowest_indexed_recorded_samples(
    full: dict[str, ReplayEpisode], experiments_cfg: ExperimentsConfig
) -> None:
    rc = experiments_cfg.replay
    for v in ("C", "D"):
        for fd, wd in zip(full[v].decisions, slim_episode(full[v], rc).decisions, strict=True):
            for fc, wc in zip(fd.candidates, wd.candidates, strict=True):
                by_index = {s.sample_index: s for s in fc.samples}
                want = sorted(by_index)[: rc.web_example_samples]
                assert [e.sample_index for e in wc.examples] == want
                for e in wc.examples:
                    s = by_index[e.sample_index]
                    assert (e.storage_ml, e.unmet_essential_ml, e.spend_usd, e.score) == (
                        s.storage_ml,
                        s.unmet_essential_ml,
                        s.spend_usd,
                        s.score,
                    )
                # A plan with no more samples than examples keeps them all and has no bands.
                assert (wc.bands is None) == (fc.n_samples <= rc.web_example_samples)


def test_everything_outside_the_candidates_is_unchanged(
    full: dict[str, ReplayEpisode], experiments_cfg: ExperimentsConfig
) -> None:
    for f in full.values():
        web = slim_episode(f, experiments_cfg.replay)
        assert (web.meta, web.actual, web.agent, web.hidden_truth) == (
            f.meta,
            f.actual,
            f.agent,
            f.hidden_truth,
        )
        for fd, wd in zip(f.decisions, web.decisions, strict=True):
            assert fd.model_dump(exclude={"candidates"}) == wd.model_dump(exclude={"candidates"})
        assert WebEpisode.model_validate_json(web.model_dump_json()) == web


def test_samples_on_different_days_are_refused(experiments_cfg: ExperimentsConfig) -> None:
    def s(i: int, days: list[int]) -> SampleFuture:
        z = [0.0] * len(days)
        return SampleFuture(
            sample_index=i,
            score=0.0,
            days=days,
            storage_ml=z,
            unmet_essential_ml=z,
            spend_usd=z,
            handover_day=None,
        )

    def cand(samples: list[SampleFuture]) -> Candidate:
        return Candidate(
            plan_id="p",
            chosen=False,
            n_samples=len(samples),
            mean_score=0.0,
            p10_score=0.0,
            p90_score=0.0,
            samples=samples,
        )

    rc = experiments_cfg.replay
    with pytest.raises(ValueError, match="different days"):
        slim_candidate(cand([s(0, [3, 4]), s(1, [3, 4]), s(2, [4, 5])]), rc)
    with pytest.raises(ValueError, match="not consecutive"):
        slim_candidate(cand([s(0, [3, 5]), s(1, [3, 5]), s(2, [3, 5])]), rc)


def test_cli_writes_slim_files_and_an_index_traced_to_the_full_files(
    full: dict[str, ReplayEpisode], tmp_path: Path
) -> None:
    src, out = tmp_path / "full", tmp_path / "web"
    (src / "episodes").mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    for v, f in full.items():
        name = f"episodes/{v}.json"
        (src / name).write_text(f.model_dump_json())
        rows.append({"file": name, "variant": v, "family": "f", "seed": 2, "roles": []})
    (src / "index.json").write_text(json.dumps({"run_id": "t", "episodes": rows}))
    assert web_main(["--full", str(src), "--out", str(out)]) == 0
    index = json.loads((out / "index.json").read_text())
    assert index["run_id"] == "t" and index["web_version"] == 1
    for row in index["episodes"]:
        body = (out / row["file"]).read_bytes()
        assert row["bytes"] == len(body) and 0 < row["gzip_bytes"] < len(body)
        assert row["full_sha256"] == hashlib.sha256((src / row["file"]).read_bytes()).hexdigest()
        WebEpisode.model_validate_json(body)
