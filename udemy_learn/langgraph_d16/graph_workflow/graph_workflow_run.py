import json
from uuid import uuid4

from mcp.types import Tool
from google.genai import Client
from langgraph.types import Command
from udemy_learn.utils.mcp_registry import MCPRegistry
from udemy_learn.langgraph_d16.graph_workflow.build_graph_workflow import build_graph


async def runner(user_request: str, client:Client, model:str):
    async with MCPRegistry().connect() as sessions:
        tools_list : list[Tool] = await sessions.discover_tools()
        graph = await build_graph(tools_list,client,model)
        config = {"configurable": {"thread_id": str(uuid4())}}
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
            initial_state,
            config=config,
        )

        while result.get("__interrupt__"):
            for pending_interrupt in result["__interrupt__"]:
                approval_request = pending_interrupt.value
                print("\nApproval required:")
                print(approval_request["message"])
                print(f"Tool: {approval_request['action']}")
                print("Arguments:")
                print(json.dumps(approval_request["arguments"], indent=2, sort_keys=True))

            while True:
                approval = input(
                    f"Approve {approval_request['action']} with these arguments? (yes/no): "
                ).strip().lower()
                if approval in {"yes", "no"}:
                    break
                print("Please enter 'yes' or 'no'.")
            # Resume the graph with the user's approval decision
            """
            The decision approval i.e True or False sent here will go to
            interrupt node and will be stored in the state variable is_approved.
            """
            result = await graph.ainvoke(
                Command(resume=approval == "yes"),
                config=config,
            )
    
        print("\nFinal State")
        print("-----------")
        print(result)


