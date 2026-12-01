from mcp.types import CallToolResult
from udemy_learn.utils.mcp_registry import MCPRegistry
from udemy_learn.langgraph_d16.state.state_graph import GraphState

def create_tool_node():
    async def tool_node(state: GraphState) -> GraphState :
        async with MCPRegistry().connect() as session:
            tools = await session.discover_tools()
            tool_name = state['action']
            arguments = state.get("action_arguments", {})
            tool_result : CallToolResult = await session.call_tool(tool_name, arguments)
            state['observations'].append(
                {
                    "action": state['action'],
                    "observation": tool_result
                }
            )
            state['current_step'] += 1
        return state
    return tool_node

