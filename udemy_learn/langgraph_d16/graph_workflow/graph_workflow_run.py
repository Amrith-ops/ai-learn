from mcp.types import Tool
from google.genai import Client
from udemy_learn.utils.mcp_registry import MCPRegistry
from udemy_learn.langgraph_d16.graph_workflow.build_graph_workflow import build_graph


async def runner(user_request: str, client:Client, model:str):
    async with MCPRegistry().connect() as sessions:
        tools_list : list[Tool] = await sessions.discover_tools()
        graph = await build_graph(tools_list,client,model)
        initial_state = {
                "user_input": user_request,
                "current_step": 0,
                "max_steps": 5,
                "actions": [],
                "observations": [],
                "finished": False,
                "final_answer": "",
                "action": ""
            }
        
        result = await graph.ainvoke(
            initial_state
        )
    
        print("\nFinal State")
        print("-----------")
        print(result)


