from crewai import Agent
from crewai.mcp import MCPServerHTTP
from crewai.mcp.filters import create_static_tool_filter

from udemy_learn.crew_ai_d17.llm import llm

researcher = Agent(
    role="AI Researcher",
    goal=("Your goal is to research AI agent concepts and provide accurate information."),
    backstory=("You are an AI researcher specialized in AI agents."),
    llm=llm,
    mcps=[
        MCPServerHTTP(
            url="http://127.0.0.1:8000/mcp",
            streamable=True,
            tool_filter=create_static_tool_filter(
                allowed_tool_names=["get_current_time"]
            ),
        )
    ],
    verbose=True
)

coder = Agent(
    role="Python Developer",
    goal=("Your goal is to create clear and correct Python code based on research."),
    backstory=("You are an experienced Python developer who writes clean and practical code."),
    llm=llm,
    verbose=True
)

reviewer = Agent(
    role="Code Reviewer",
    goal=("Your goal is to review generated code and identify problems."),
    backstory=("You are a senior Python reviewer focused on correctness and quality."),
    llm=llm,
    verbose=True
)