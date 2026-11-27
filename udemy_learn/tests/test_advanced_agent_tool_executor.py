from contextlib import asynccontextmanager
import unittest
from unittest.mock import AsyncMock, patch

from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, ErrorData, TextContent

from udemy_learn.advanced_agent.tool_executor import (
    ToolExecutionError,
    execute_and_parse_tool_response,
    execute_tool_with_retry,
    parse_tool_response,
)
from udemy_learn.utils.mcp_registry import MCPRegistry


class AdvancedAgentToolExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_transient_mcp_timeouts_then_parses_result(self) -> None:
        result = CallToolResult(
            content=[TextContent(type="text", text="Sunny, 20 C")],
            isError=False,
        )
        timeout = McpError(ErrorData(code=408, message="Request timed out"))
        registry = MCPRegistry(servers=())
        with (
            patch.object(
                registry,
                "call_tool",
                new_callable=AsyncMock,
                side_effect=[timeout, timeout, result],
            ) as execute,
            patch(
                "udemy_learn.advanced_agent.tool_executor.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep,
        ):
            response = await execute_and_parse_tool_response(
                registry,
                "get_weather",
                {"city": "Paris"},
            )

        self.assertEqual(response, "Sunny, 20 C")
        self.assertEqual(execute.await_count, 3)
        self.assertEqual(sleep.await_count, 2)

    async def test_does_not_retry_non_transient_mcp_errors(self) -> None:
        error = McpError(ErrorData(code=-32602, message="Invalid arguments"))
        registry = MCPRegistry(servers=())
        with patch.object(
            registry,
            "call_tool",
            new_callable=AsyncMock,
            side_effect=error,
        ) as execute:
            with self.assertRaises(ToolExecutionError) as raised:
                await execute_tool_with_retry(registry, "get_weather", {})

        self.assertIs(raised.exception.__cause__, error)
        self.assertEqual(raised.exception.attempts, 1)
        self.assertFalse(raised.exception.retries_exhausted)
        self.assertEqual(execute.await_count, 1)

    async def test_reports_attempt_count_after_retry_limit_is_exhausted(self) -> None:
        timeout = McpError(ErrorData(code=408, message="Request timed out"))
        registry = MCPRegistry(servers=())
        with (
            patch.object(
                registry,
                "call_tool",
                new_callable=AsyncMock,
                side_effect=timeout,
            ) as execute,
            patch(
                "udemy_learn.advanced_agent.tool_executor.asyncio.sleep",
                new_callable=AsyncMock,
            ) as sleep,
        ):
            with self.assertRaises(ToolExecutionError) as raised:
                await execute_tool_with_retry(registry, "get_weather", {})

        self.assertEqual(raised.exception.attempts, 3)
        self.assertTrue(raised.exception.retries_exhausted)
        self.assertEqual(execute.await_count, 3)
        self.assertEqual(sleep.await_count, 2)

    async def test_does_not_retry_tool_reported_errors(self) -> None:
        result = CallToolResult(
            content=[TextContent(type="text", text="Service unavailable")],
            isError=True,
        )
        registry = MCPRegistry(servers=())
        with patch.object(
            registry,
            "call_tool",
            new_callable=AsyncMock,
            return_value=result,
        ) as execute:
            response = await execute_tool_with_retry(registry, "get_weather", {})
        with self.assertRaisesRegex(RuntimeError, "get_weather.*failed"):
            parse_tool_response(response, "get_weather")

        self.assertEqual(execute.await_count, 1)

    def test_parses_structured_content_when_no_text_is_returned(self) -> None:
        result = CallToolResult(
            content=[],
            structuredContent={"temperature": 20},
            isError=False,
        )

        self.assertEqual(
            parse_tool_response(result, "get_weather"),
            '{"temperature": 20}',
        )

    async def test_loop_records_attempt_count_and_marks_task_failed(self) -> None:
        from udemy_learn.advanced_agent.loop import run_advanced_agent_loop

        @asynccontextmanager
        async def fake_connect(_registry):
            yield object()

        planner_decisions = [
            {
                "task": "Get the weather",
                "tool_name": "get_weather",
                "arguments": {"city": "Paris"},
                "task_state": "pending",
                "reason": "",
            },
            {
                "task": "Get the weather",
                "tool_name": None,
                "arguments": {},
                "task_state": "failed",
                "reason": "Tool failed after three attempts.",
            },
            {
                "task": "Compare the forecast",
                "tool_name": None,
                "arguments": {},
                "task_state": "failed",
                "reason": "The weather task did not produce forecast data.",
            },
        ]
        with (
            patch(
                "udemy_learn.advanced_agent.loop.MCPRegistry.connect",
                fake_connect,
            ),
            patch(
                "udemy_learn.advanced_agent.loop.pick_high_similar_records",
                return_value=[],
            ),
            patch(
                "udemy_learn.advanced_agent.loop.fetch_task_list_from_td_agent",
                new_callable=AsyncMock,
                return_value={
                    "decision": "CreateTasks",
                    "answer": "",
                    "tasks": [
                        {"task": "Get the weather", "state": "pending"},
                        {"task": "Compare the forecast", "state": "pending"},
                    ],
                },
            ),
            patch(
                "udemy_learn.advanced_agent.loop.tool_discovery",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "udemy_learn.advanced_agent.loop.planner_agent",
                new_callable=AsyncMock,
                side_effect=planner_decisions,
            ) as planner,
            patch(
                "udemy_learn.advanced_agent.loop.execute_and_parse_tool_response",
                new_callable=AsyncMock,
                side_effect=ToolExecutionError(
                    "get_weather",
                    3,
                    "Automatic retry limit exhausted: temporary timeout",
                    retries_exhausted=True,
                ),
            ) as execute,
            patch(
                "udemy_learn.advanced_agent.loop.answer_agent",
                new_callable=AsyncMock,
                return_value="The weather task could not be completed.",
            ) as answer,
            patch(
                "udemy_learn.advanced_agent.loop.save_new_responses",
                new_callable=AsyncMock,
            ) as save_response,
            patch("builtins.print") as print_log,
        ):
            state = await run_advanced_agent_loop(
                "Get the weather for Paris",
                object(),
                "test-model",
            )

        self.assertEqual(planner.await_count, 3)
        self.assertEqual(execute.await_count, 1)
        answer.assert_awaited_once()
        save_response.assert_awaited_once_with(
            "Get the weather for Paris",
            "The weather task could not be completed.",
        )
        self.assertEqual(state.tasks[0]["state"], "failed")
        self.assertEqual(state.tasks[1]["state"], "failed")
        self.assertTrue(state.finished)
        self.assertEqual(
            state.final_answer,
            "The weather task could not be completed.",
        )
        self.assertIn("3 attempts", state.observations[0]["observation"])
        self.assertIn(
            "do not retry this call again",
            state.observations[0]["observation"],
        )
        logged_output = "\n".join(
            str(call.args[0])
            for call in print_log.call_args_list
            if call.args
        )
        self.assertIn("TASKS CREATED", logged_output)
        self.assertIn("CURRENT TASK: Get the weather", logged_output)
        self.assertIn('ACTION: get_weather({"city": "Paris"})', logged_output)
        self.assertIn("TOOL RESPONSE for get_weather", logged_output)
        self.assertIn("failed after 3 attempts", logged_output)
        self.assertIn("AGENT RUN SUMMARY", logged_output)
        self.assertIn("Task", logged_output)
        self.assertIn("Action", logged_output)
        self.assertIn("Observation", logged_output)
        self.assertIn("Status", logged_output)
        self.assertIn("=" * 72, logged_output)

    async def test_finish_decision_skips_task_loop_and_tool_discovery(self) -> None:
        from udemy_learn.advanced_agent.loop import run_advanced_agent_loop

        memory = [
            {
                "user_request": "What is SQLite?",
                "assistant_response": "SQLite is an embedded database.",
                "score": 0.92,
                "created_at": "2026-11-14 12:00:00",
            }
        ]
        with (
            patch(
                "udemy_learn.advanced_agent.loop.pick_high_similar_records",
                return_value=memory,
            ),
            patch(
                "udemy_learn.advanced_agent.loop.fetch_task_list_from_td_agent",
                new_callable=AsyncMock,
                return_value={
                    "decision": "Finish",
                    "answer": "SQLite is an embedded database.",
                    "tasks": [],
                },
            ),
            patch("udemy_learn.advanced_agent.loop.MCPRegistry.connect") as connect,
            patch(
                "udemy_learn.advanced_agent.loop.tool_discovery",
                new_callable=AsyncMock,
            ) as discover_tools,
            patch(
                "udemy_learn.advanced_agent.loop.answer_agent",
                new_callable=AsyncMock,
            ) as answer,
            patch(
                "udemy_learn.advanced_agent.loop.save_new_responses",
                new_callable=AsyncMock,
            ) as save_response,
            patch("builtins.print"),
        ):
            state = await run_advanced_agent_loop(
                "What is SQLite?",
                object(),
                "test-model",
            )

        self.assertTrue(state.finished)
        self.assertEqual(state.final_answer, "SQLite is an embedded database.")
        self.assertEqual(state.tasks, [])
        self.assertEqual(state.memory, memory)
        save_response.assert_awaited_once_with(
            "What is SQLite?",
            "SQLite is an embedded database.",
        )
        connect.assert_not_called()
        discover_tools.assert_not_awaited()
        answer.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
