import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from mcp.types import CallToolResult, Tool

from udemy_learn.utils.mcp_registry import MCPRegistry, MCPServerConfig


class MCPRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_routes_a_tool_to_the_server_that_advertised_it(self) -> None:
        time_tool = Tool(
            name="get_current_time",
            description="Get the current time.",
            inputSchema={"type": "object"},
        )
        count_words_tool = Tool(
            name="count_words",
            description="Count words in text.",
            inputSchema={"type": "object"},
        )
        learning_session = SimpleNamespace(
            list_tools=AsyncMock(
                return_value=SimpleNamespace(tools=[time_tool]),
            ),
            call_tool=AsyncMock(return_value=CallToolResult(content=[], isError=False)),
        )
        text_session = SimpleNamespace(
            list_tools=AsyncMock(
                return_value=SimpleNamespace(tools=[count_words_tool]),
            ),
            call_tool=AsyncMock(return_value=CallToolResult(content=[], isError=False)),
        )
        sessions = {
            "http://learning/mcp": learning_session,
            "http://text/mcp": text_session,
        }

        @asynccontextmanager
        async def fake_connect(server_url: str):
            yield sessions[server_url]

        registry = MCPRegistry(
            [
                MCPServerConfig("learning-tools", "http://learning/mcp"),
                MCPServerConfig("text-utilities", "http://text/mcp"),
            ]
        )
        with patch("udemy_learn.utils.mcp_registry.connect", fake_connect):
            async with registry.connect():
                self.assertEqual(
                    await registry.discover_tools(),
                    [time_tool, count_words_tool],
                )
                await registry.call_tool("count_words", {"text": "one two"})

        text_session.call_tool.assert_awaited_once_with(
            "count_words",
            {"text": "one two"},
        )
        learning_session.call_tool.assert_not_awaited()

    async def test_rejects_duplicate_tool_names_across_servers(self) -> None:
        tool = Tool(
            name="shared_tool",
            description="A duplicated tool.",
            inputSchema={"type": "object"},
        )
        first_session = SimpleNamespace(
            list_tools=AsyncMock(return_value=SimpleNamespace(tools=[tool])),
        )
        second_session = SimpleNamespace(
            list_tools=AsyncMock(return_value=SimpleNamespace(tools=[tool])),
        )
        sessions = {
            "http://first/mcp": first_session,
            "http://second/mcp": second_session,
        }

        @asynccontextmanager
        async def fake_connect(server_url: str):
            yield sessions[server_url]

        registry = MCPRegistry(
            [
                MCPServerConfig("first", "http://first/mcp"),
                MCPServerConfig("second", "http://second/mcp"),
            ]
        )
        with (
            patch("udemy_learn.utils.mcp_registry.connect", fake_connect),
            self.assertRaisesRegex(ValueError, "Duplicate MCP tool"),
        ):
            async with registry.connect():
                await registry.discover_tools()


if __name__ == "__main__":
    unittest.main()
