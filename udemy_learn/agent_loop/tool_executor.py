"""Discover and execute MCP tools during an agent run."""

from collections.abc import Sequence
from typing import Any

from mcp.types import CallToolResult, Tool

from udemy_learn.utils.mcp_registry import MCPRegistry
from udemy_learn.utils.tool_selection_parser import (
    format_tool_result,
    parse_tool_selection,
)


async def tool_discovery(registry: MCPRegistry) -> list[Tool]:
    """Discover tools across the connected MCP server registry."""
    return await registry.discover_tools()


async def parse_planner_response_tool_res(
    response: str,
    tools: Sequence[Tool],
    registry: MCPRegistry,
) -> tuple[str, dict[str, Any], CallToolResult]:
    """Validate a planner tool choice and execute it through the MCP registry."""
    tool_name, arguments = parse_tool_selection(response, tools)
    if tool_name is None:
        raise ValueError("The planner must select a tool before it can be executed.")
    result = await registry.call_tool(tool_name, arguments)
    return tool_name, arguments, result


def format_planner_tool_result(result: CallToolResult, tool_name: str) -> str:
    """Format the result of a successful planner-selected tool call."""
    return format_tool_result(result, tool_name)
