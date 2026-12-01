from google.genai import Client
from mcp.types import Tool
from udemy_learn.agent_loop.planner import fetch_next_action_recommendation_planner
from udemy_learn.agent_loop.agent_loop_workflow import _read_planner_decision
from udemy_learn.langgraph_d16.state.state_graph import GraphState
from udemy_learn.utils.state import AgentState

"""
Since the node in a langgraph can only take Graphstate as input cannot take
any other inputs, on the other hand planner agent (i.e fetch_next_action_recommendation_planner)
takes client, model_name, agent_state, and list of tool as input
Hence i need to create a closure here i.e create nested function send
client, model_name,list of tools in outside function and Graphstate coming from
Langgraph flow
"""

async def create_planner_node(
        client: Client,
        model: str,
        tools: list[Tool]
):
    async def planner_node(state: GraphState):
        # remember a node takes graphstate and returns the updated graphstate
        agent_state = AgentState(
            user_input=state["user_input"],
            current_step=state.get("current_step", 0),
            max_steps=state.get("max_steps", 5),
            actions=state.get("actions", []),
            observations=state.get("observations", []),
            finished=state.get("finished", False),
            final_answer=state.get("final_answer") or None,
        )
        planner_agent_response = await fetch_next_action_recommendation_planner(
            tools,
            agent_state,
            client,
            model

        )
        print(f"the planner agent returned tool name : {planner_agent_response}")
        tool_name, arguments, final_answer = _read_planner_decision(planner_agent_response, tools)
        if tool_name is not None:
            state["actions"].append(tool_name)
            state["action"] = tool_name
            state["action_arguments"] = arguments
        state['final_answer'] = final_answer
        state['finished'] = tool_name is None

        return state
    return planner_node