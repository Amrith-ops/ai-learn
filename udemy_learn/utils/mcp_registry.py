"""
What are the problems MCP registry solves?
What if i need to consume multiple MCP servers?
Let's say if i send all the available mcp tools to the planner agent 
it might suggest which tool to be called in next step, but how does 
the executor i.e python code knows which method or tool is exposed by
which mcp server?
So i need a way to check if the planner agent recommended tool is present in 
mcp server or not if its present then execute it
How does know the agentic flow looks like
User query --> task decomposition using task decomposer agent --> fetch all the tools
available for the planner agent to decide --> send following things in planner agent
prompt 1. tasks list created by task decomposer 2. agent state which records 
task list,next action recommended by the planner agent as a part of a task,
observations(i.e result send by the tool),final answer, memory(i.e text pulled
from chromadb which is more relevant to given user query) --> take the next action
recommended from agent response by calling mcp registry --> in mcp registry relevant
client is called with the function or tool picked from planner agent --> pick the result
from the tool and record it in observation parameter in agent state --> once agentic loop is 
completed create the final anwer using answer agent
"""