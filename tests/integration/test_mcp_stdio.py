"""The MCP server over real stdio (a subprocess), as an MCP host would launch it; no LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

from mcp_server.__main__ import main, make_session
from scripts.demo_mcp_episode import play
from telemetry import tracing


def test_full_episode_over_stdio_with_traces(tmp_path: Path) -> None:
    log = tmp_path / "log"
    args = ["-m", "mcp_server", "--family", "pipe_failure", "--seed", "0"]
    args += ["--log-dir", str(log), "--trace"]
    params = StdioServerParameters(command=sys.executable, args=args)

    async def run() -> int:
        async with Client(params) as client:
            return await play(client, verbose=False)

    n = anyio.run(run)
    summary = json.loads((log / "episode.json").read_text())
    assert summary["status"] == "complete" and summary["decisions"] == n > 0
    assert len((log / "decisions.jsonl").read_text().splitlines()) == n
    spans = tracing.read_jsonl(log / "traces.jsonl")
    assert sum(s["name"].startswith("invoke_agent ") for s in spans) == n
    assert sum(s["name"] == "decision_gate" for s in spans) == n


def test_only_development_seeds_are_served(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--family", "drought", "--seed", "1000"]) == 2
    assert "not a development seed" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unknown family"):
        make_session("tsunami", 0, None, None)
    with pytest.raises(ValueError, match="unknown mismatch"):
        make_session("drought", 0, "extreme", None)
