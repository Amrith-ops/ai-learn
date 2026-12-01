from langgraph.types import interrupt
from udemy_learn.langgraph_d16.state.state_graph import GraphState


def create_approval_node(state: GraphState):
    decision = interrupt(
        {
            "message": "Approve this tool call?",
            "action": state["action"],
            "arguments": state.get("action_arguments", {}),
        }
    )

    state["is_approved"] = decision
    return state
