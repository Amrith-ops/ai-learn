"""Connect to multiple MCP servers and route calls to their owning sessions."""

from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from mcp import ClientSession
from mcp.types import CallToolResult, Tool

from udemy_learn.mcp_client.client import (
    DEFAULT_SERVER_URL,
    connect,
    discover_tools,
    execute_tool,
)

DEFAULT_TEXT_SERVER_URL = "http://127.0.0.1:8001/mcp"


@dataclass(frozen=True)
class MCPServerConfig:
    """Connection details for one MCP server."""

    name: str
    url: str


DEFAULT_MCP_SERVERS = (
    MCPServerConfig(name="learning-tools", url=DEFAULT_SERVER_URL),
    MCPServerConfig(name="text-utilities", url=DEFAULT_TEXT_SERVER_URL),
)
"""
Let's say the planner gives me tool name i should execute along with arguments
To execute the tool from mcp, i need which tool belongs to which mcp server
which means i need to map which tool name belongs to which client session
{
    "tool_name": mcp_client_session
}
"""

class MCPRegistry:
    """Discover tools across configured servers and dispatch calls by tool name."""

    def __init__(
        self,
        servers: Sequence[MCPServerConfig] = DEFAULT_MCP_SERVERS,
    ) -> None:
        self._servers = tuple(servers)
        server_names = [server.name for server in self._servers]
        if len(server_names) != len(set(server_names)):
            raise ValueError("MCP server names must be unique.")
        self._sessions: dict[str, ClientSession] = {}
        self._tool_sessions: dict[str, ClientSession] = {}

    @asynccontextmanager
    async def connect(self) -> AsyncGenerator["MCPRegistry", None]:
        """Open all configured server sessions for the duration of the context."""
        if self._sessions:
            raise RuntimeError("This MCP registry is already connected.")

        async with AsyncExitStack() as stack:
            try:
                for server in self._servers:
                    self._sessions[server.name] = await stack.enter_async_context(
                        connect(server.url)
                    )
                yield self
            finally:
                self._sessions.clear()
                self._tool_sessions.clear()

    async def discover_tools(self) -> list[Tool]:
        """Return all server tools and record the session owning each tool."""
        if not self._sessions:
            raise RuntimeError("Connect the MCP registry before discovering tools.")

        tools: list[Tool] = []
        tool_sessions: dict[str, ClientSession] = {}
        tool_servers: dict[str, str] = {}
        self._tool_sessions.clear()
        for server_name, session in self._sessions.items():
            for tool in await discover_tools(session):
                if tool.name in tool_sessions:
                    raise ValueError(
                        f"Duplicate MCP tool {tool.name!r} is exposed by "
                        f"{tool_servers[tool.name]!r} and {server_name!r}."
                    )
                tools.append(tool)
                tool_sessions[tool.name] = session
                tool_servers[tool.name] = server_name

        self._tool_sessions = tool_sessions
        return tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> CallToolResult:
        """Call a previously discovered tool on the server that exposes it."""
        session = self._tool_sessions.get(tool_name)
        if session is None:
            raise ValueError(
                f"MCP tool {tool_name!r} is unknown or has not been discovered."
            )
        return await execute_tool(session, tool_name, arguments)
