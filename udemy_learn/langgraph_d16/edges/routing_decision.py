from udemy_learn.langgraph_d16.state.state_graph import GraphState

def routing_decision(state: GraphState) -> str:
    if state['finished']:
        return "FINISH"
    return "tool"

def routing_stop_continue(state: GraphState) -> str:
    if state["current_step"] >= 5:
        return "STOP"
    return "continue"