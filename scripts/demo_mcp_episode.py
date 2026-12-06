"""Play one 90-day episode through the MCP server over stdio (Phase 3c demo; no LLM, $0).

Launches ``python -m mcp_server`` as a subprocess, exactly as a desktop AI assistant would,
and drives it with a simple scripted client: at each decision it reads the context, simulates
every restriction level (plus the emergency repair once it is offered), compares them on
shared samples and commits the top-ranked plan. The server logs decisions, the outcome and
(with ``--trace``) spans to ``--log-dir``.

    python -m scripts.demo_mcp_episode --family drought --seed 0 --trace
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp import Client, StdioServerParameters
from mcp_types import TextContent

N_SAMPLES = 3  # forecast samples per plan (count); 4-5 plans x 3 fits the rollout budget


async def play(client: Client, verbose: bool = True) -> int:
    """Run the scripted client until the episode ends; returns the number of decisions."""

    async def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = await client.call_tool(name, args)
        block = res.content[0]
        assert isinstance(block, TextContent)
        return json.loads(block.text)

    decisions = 0
    while "code" not in (obs := await call("observe_world", {})):
        actions = await call("list_actions", {})
        await call("get_forecast", {})
        plans: list[dict[str, Any]] = [{"restriction": level} for level in (0, 1, 2, 3)]
        emergency = [r for r in actions["repairs"] if r["id"] == "emergency_main"]
        if emergency and emergency[0]["status"] == "available" and emergency[0]["feasible_now"]:
            plans.append({"restriction": obs["restriction_level"], "repair": "emergency_main"})
        ids: list[str] = []
        for plan in plans:
            out = await call("simulate_plan", {"plan": plan, "n_samples": N_SAMPLES})
            if "plan_id" in out:
                ids.append(out["plan_id"])
        table = await call("compare_plans", {"plan_ids": ids})
        best = table["rows"][0]
        commit = await call(
            "propose_commit", {"plan_id": best["plan_id"], "rationale": "top paired mean"}
        )
        decisions += 1
        if verbose:
            print(
                f"day {obs['day']:2d}: storage {obs['storage_ml']:7.0f} ML, "
                f"committed {best['plan_id']:28} mean {best['mean_shared']:.4f} "
                f"({'accepted' if commit.get('accepted') else 'rejected'})"
            )
    return decisions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", default="drought")
    ap.add_argument("--seed", type=int, default=0, help="a development seed")
    ap.add_argument("--log-dir", type=Path, default=Path("results/mcp/demo"))
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    server_args = ["-m", "mcp_server", "--family", args.family, "--seed", str(args.seed)]
    server_args += ["--log-dir", str(args.log_dir)] + (["--trace"] if args.trace else [])
    params = StdioServerParameters(command=sys.executable, args=server_args)

    async def run() -> int:
        async with Client(params) as client:
            return await play(client)

    n = anyio.run(run)
    summary = json.loads((args.log_dir / "episode.json").read_text())
    print(
        f"\n{n} decisions; server log: {args.log_dir}/ (status {summary['status']}, "
        f"score {summary.get('score', float('nan')):.4f}, lower is better)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
