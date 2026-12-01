from udemy_learn.langgraph_d16.state.state_graph import GraphState

def routing_decision(state: GraphState) -> str:
    """
    conditional edge in langgraph to route to tool node or answer node based on the finished state variable
    1. if finished is True, route to answer node
    2. else route to tool node
    """
    if state['finished']:
        return "FINISH"
    return "approval"

def routing_stop_continue(state: GraphState) -> str:
    """
    conditional edge in langgraph to route to stop or continue based on the current_step and max_steps state variables
    1. if current_step >= max_steps, route to stop
    2. else route to continue
    3. max_steps is set to 5 in the planner node
    """
    if state["current_step"] >= 5:
        return "STOP"
    return "continue"

def routing_approval(state: GraphState) -> str:
    """
    conditional edge in langgraph to route to approval node or rejected node based on the is_approved state variable
    """
    if state["is_approved"]:
        return "approved"
    return "rejected"