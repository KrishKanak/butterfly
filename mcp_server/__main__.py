"""Serve one city episode over MCP stdio: ``python -m mcp_server --family drought --seed 0``.

The family, seed and mismatch level are chosen here, on the server side, and are never
sent to the client. Only development seeds are accepted (held-out test seeds are reserved
for Phase 4). Decisions are logged to ``<log-dir>/decisions.jsonl`` as they close and the
run's metadata and outcome to ``<log-dir>/episode.json`` (``status: incomplete`` if the
client disconnects before day 90).
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import anyio
from mcp.server.stdio import stdio_server

from counterfactual.evaluate import Objective
from mcp_server.server import build_server
from mcp_server.session import CitySession
from simulation.config import load_agent, load_experiments, load_scenarios, load_world
from simulation.runner import make_episode
from telemetry import tracing


def make_session(family: str, seed: int, mismatch: str | None, log_dir: Path | None) -> CitySession:
    """A session on a development-seed episode; raises ``ValueError`` on a bad choice."""
    world, scen, agent, exp = load_world(), load_scenarios(), load_agent(), load_experiments()
    if seed not in exp.seeds.dev:
        raise ValueError(f"seed {seed} is not a development seed {list(exp.seeds.dev)}")
    if family not in scen.families:
        raise ValueError(f"unknown family {family!r}; choose from {list(scen.families)}")
    level = mismatch or exp.grid.primary_mismatch
    if level not in scen.mismatch_levels:
        raise ValueError(f"unknown mismatch level {level!r}")
    ep = make_episode(world, scen, family, level, seed)
    objective = Objective.from_config(world, exp.objective)
    episode_id = log_dir.name if log_dir is not None else "mcp"  # a timestamp, not family/seed
    return CitySession(ep, agent, world, objective, log_dir, episode_id)


async def serve(session: CitySession) -> None:
    server = build_server(session)
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        session.close()
        tracing.shutdown()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", required=True)
    ap.add_argument("--seed", type=int, required=True, help="a development seed")
    ap.add_argument("--mismatch", default=None, help="default: the primary mismatch level")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ap.add_argument("--log-dir", type=Path, default=Path("results/mcp") / stamp)
    ap.add_argument("--trace", action="store_true", help="write spans to <log-dir>/traces.jsonl")
    args = ap.parse_args(argv)
    if args.trace:  # before the session opens its first decision; global too, so the
        # MCP SDK's request spans are exported as well
        tracing.configure_jsonl(args.log_dir / "traces.jsonl", set_global=True)
    try:
        session = make_session(args.family, args.seed, args.mismatch, args.log_dir)
    except ValueError as exc:
        tracing.shutdown()
        print(f"error: {exc}", file=sys.stderr)
        return 2
    anyio.run(serve, session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
