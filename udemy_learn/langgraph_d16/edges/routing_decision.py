from udemy_learn.langgraph_d16.state.state_graph import GraphState

def routing_decision(state: GraphState) -> str:
    if state["action"] == "FINISH":
        return "END"
    return "tool"