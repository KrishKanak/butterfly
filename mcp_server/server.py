"""The MCP server (SPEC.md §8.3): the city's tools over stdio, through the one tool registry.

Every call goes to ``CitySession.call``, which goes to the same ``ToolRegistry`` the
in-process planner uses. A tool's output is the registry's full-precision model: its
canonical JSON (``tool_output_json``) as text content and the same object as structured
content. A ``ToolError`` is returned as a tool result with ``is_error`` set, so a client
model can read it and correct itself (never as a protocol error).

Run: ``python -m mcp_server --family drought --seed 0`` (dev seeds only).
"""

from __future__ import annotations

import json
from typing import Any

import mcp_types as types
from mcp.server import Server, ServerRequestContext

from agents.schemas import ToolError
from agents.tools import TOOL_IO, TOOL_NAMES, tool_output_json
from mcp_server.session import CitySession

SERVER_NAME = "butterfly-city"

INSTRUCTIONS = (
    "You operate a simulated city water system for a 90-day episode. Each decision opens "
    "at a replan point. Read observe_world, get_forecast, list_actions and get_history; "
    "simulate candidate plans with simulate_plan (charged per new sample against the "
    "decision's rollout budget) and compare them with compare_plans; then commit one plan "
    "with propose_commit. Any simulated plan or the no-change baseline can be committed. "
    "An accepted commit ends the decision: the world's decision gate applies it and the "
    "world runs to the next replan point (call observe_world to see it; the gate's verdict "
    "appears in get_history). A refused commit may be retried once per decision; a second "
    "refused commit, or reaching the decision's tool-call limit without a commit, applies a "
    "fixed fallback rule instead. Units: water in "
    "megalitres (ML), money in dollars (USD), time in days. Lower scores are better."
)

DESCRIPTIONS: dict[str, str] = {
    "observe_world": "Current permitted observations: day, storage and capacity, restriction "
    "level, budget and spend, satisfaction, network failure status, the previous day's "
    "inflow, delivery and demand index, repairs and pending imports.",
    "get_forecast": "Probabilistic inflow and demand forecast for the coming weeks "
    "(quantiles), plus the public hazard model.",
    "list_actions": "The plan space now (restriction levels, repairs, import options) with "
    "costs and constraints, the no-change baseline plan id and the rollout budget left.",
    "simulate_plan": "Roll a plan out on the first n_samples (1-10) of this decision's "
    "shared forecast samples, to the end of the episode, on the planning model. Charges one "
    "rollout per new sample to the decision's rollout budget; samples already run are free.",
    "compare_plans": "Head-to-head table of plans simulated in this decision, ranked on "
    "the samples they share (paired): mean, 90th-percentile score, paired difference to "
    "the best plan with its standard error, essential shortfall and spend.",
    "get_history": "Past daily observations and earlier decisions with the world decision "
    "gate's verdict and reason.",
    "propose_commit": "Submit a plan to the decision gate. It must be a plan simulated in "
    "this decision or the no-change baseline, and feasible now.",
}


def tool_list() -> list[types.Tool]:
    """The seven §8.1 tools with request and success-output JSON schemas."""
    return [
        types.Tool(
            name=name,
            description=DESCRIPTIONS[name],
            input_schema=TOOL_IO[name][0].model_json_schema(),
            output_schema=TOOL_IO[name][1].model_json_schema(),
        )
        for name in TOOL_NAMES
    ]


def to_call_result(out: Any) -> types.CallToolResult:
    """A registry output as an MCP tool result: canonical JSON text plus the same object."""
    text = tool_output_json(out)
    return types.CallToolResult(
        content=[types.TextContent(text=text)],
        structured_content=json.loads(text),
        is_error=isinstance(out, ToolError),
    )


def build_server(session: CitySession) -> Server[Any]:
    """A low-level MCP server whose every tool call is ``session.call``."""

    async def list_tools(
        _ctx: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tool_list())

    async def call_tool(
        _ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        # Synchronous on purpose: one call finishes before the next starts.
        return to_call_result(session.call(params.name, params.arguments or {}))

    return Server(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
