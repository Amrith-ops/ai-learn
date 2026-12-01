from google.genai import Client
from udemy_learn.advanced_agent.answer_agent import answer_agent
from udemy_learn.langgraph_d16.state.state_graph import GraphState
from udemy_learn.utils.state import AgentState

def create_answer_agent_node(client: Client, model: str):
    async def answer_agent_node(state: GraphState) -> GraphState:
        agent_state = AgentState(
            user_input=state["user_input"],
            current_step=state.get("current_step", 0),
            max_steps=state.get("max_steps", 5),
            actions=state.get("actions", []),
            observations=state.get("observations", []),
            tasks=state.get("tasks", []),
            current_task=state.get("current_task", ""),
            memory=state.get("memory", []),
            results=state.get("results", []),
            finished=state.get("finished", False),
            final_answer=state.get("final_answer") or None,
        )
        state["final_answer"] = await answer_agent(client, model, agent_state)
        print("Final answer generated:", state["final_answer"])
        return state

    return answer_agent_node