import asyncio

from google.genai import Client

from udemy_learn.utils.assistant import generate_assistant_reply


def edge_case_agent_prompt(task: str) -> str:
    return f"""
    You are an Edge-Case Analyst.

    Analyze the user's task and identify:
    1. Important edge cases and boundary conditions
    2. Likely failure modes or ambiguous requirements
    3. Questions the implementation should resolve or handle

    Do not implement the task. Keep the analysis concise and actionable.

    Task:
    {task}
    """


async def edge_case_worker(task: str, client: Client, model: str) -> str:
    prompt = edge_case_agent_prompt(task)
    return await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages=[{"role": "user", "content": prompt}],
        system_instruction="You are an edge-case analyst",
    )
