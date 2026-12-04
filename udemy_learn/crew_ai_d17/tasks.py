from crewai import Task
from udemy_learn.crew_ai_d17.agents import researcher, coder, reviewer

research_task = Task(
    name="Research AI Agent Concepts",
    description = ( "Explain the agent loop, tools, "
            "state and observations. "
            "Before completing the task, use "
            "the MCP Current Time tool and "
            "include the returned time."
    ),
    expected_output = (
        "A concise technical explanation "
        "including the current time "
        "obtained from the MCP tool."
    ),
    agent = researcher
)

coding_task = Task(
    name="Create Python Example of AI Agent Loop",
    description = (
        "Using the research provided by "
        "the researcher, create a simple "
        "Python example of an AI agent loop."
    ),
    expected_output = (
        "A working Python example demonstrating "
        "the AI agent loop with the researched concepts."
    ),
    agent = coder,
    context = [
        research_task
    ]
)

review_task = Task(
    name="Review Python Code Example",
    description = (
        "Review the Python code produced "
        "by the developer. Identify "
        "errors and suggest improvements."
    ),
    expected_output = (
        "A code review containing "
        "identified problems and "
        "recommended improvements."
    ),
    context = [
        coding_task
    ],
    agent = reviewer
)