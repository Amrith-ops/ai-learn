from mcp.types import Tool
from google.genai import Client
from langgraph.graph import (
    StateGraph,
    START,
    END
)
from udemy_learn.langgraph_d16.state.state_graph import GraphState
from udemy_learn.langgraph_d16.planner_node.planner_node_graph import create_planner_node
from udemy_learn.langgraph_d16.answer_node.answer_agent_node import create_answer_agent_node
from udemy_learn.langgraph_d16.edges.routing_decision import routing_decision, routing_stop_continue
from udemy_learn.langgraph_d16.tool_node.Tool_Executor_Node import create_tool_node

async def build_graph(tools: list[Tool],client: Client, model:str):
    # step 1: Create graph state
    builder = StateGraph(GraphState)

    # step 2: create planner node
    planner_node = await create_planner_node(client, model,tools)
    answer_node = create_answer_agent_node(client, model)

    # step 3: send graph state to planner node

    builder.add_node(
        "planner",
        planner_node
    )

    builder.add_node(
        "answer",
        answer_node
    )

    builder.add_edge(
        START,"planner"
    )

    builder.add_conditional_edges(
        "planner", routing_decision, {
            "tool": "tool",
            "FINISH": "answer"
        }
    )

    builder.add_edge("answer", END)

    tool_node = create_tool_node()

    builder.add_node(
        "tool",
        tool_node
    )

    builder.add_conditional_edges(
        "tool",
        routing_stop_continue,
        {
            "STOP": "answer",
            "continue": "planner"
        }

    )
    builder.add_edge("answer",END)

    return builder.compile()


