import unittest
from unittest.mock import patch

from udemy_learn.langgraph_d16.answer_node.answer_agent_node import (
    create_answer_agent_node,
)
from udemy_learn.utils.state import AgentState


class LangGraphAnswerAgentNodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_generates_final_answer_from_graph_state(self) -> None:
        client = object()
        state = {
            "user_input": "Find the weather for Paris",
            "actions": ["get_weather(city='Paris')"],
            "observations": [
                {
                    "step": 1,
                    "action": "get_weather(city='Paris')",
                    "observation": "Sunny, 20 C",
                }
            ],
            "current_step": 1,
            "max_steps": 5,
            "finished": True,
            "final_answer": "",
        }

        with patch(
            "udemy_learn.langgraph_d16.answer_node.answer_agent_node.answer_agent",
            return_value="Paris is sunny at 20 C.",
        ) as answer_agent:
            answer_node = create_answer_agent_node(client, "test-model")
            result = await answer_node(state)

        self.assertIs(result, state)
        self.assertEqual(result["final_answer"], "Paris is sunny at 20 C.")
        answer_agent.assert_awaited_once()
        self.assertIs(answer_agent.await_args.args[0], client)
        self.assertEqual(answer_agent.await_args.args[1], "test-model")
        agent_state = answer_agent.await_args.args[2]
        self.assertIsInstance(agent_state, AgentState)
        self.assertEqual(agent_state.user_input, "Find the weather for Paris")
        self.assertEqual(agent_state.actions, state["actions"])
        self.assertEqual(agent_state.observations, state["observations"])


if __name__ == "__main__":
    unittest.main()
