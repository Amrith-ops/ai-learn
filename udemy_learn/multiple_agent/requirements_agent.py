import asyncio

from google.genai import Client

from udemy_learn.utils.assistant import generate_assistant_reply


def requirements_agent_prompt(task: str) -> str:
    return f"""
    You are a Requirements Analyst.

    Analyze the user's task and extract:
    1. Explicit requirements and expected deliverables
    2. Constraints and assumptions
    3. Acceptance criteria that can be used to judge completion

    Do not implement the task. Keep the analysis concise and specific.

    Task:
    {task}
    """


async def requirements_worker(task: str, client: Client, model: str) -> str:
    prompt = requirements_agent_prompt(task)
    return await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages=[{"role": "user", "content": prompt}],
        system_instruction="You are a requirements analyst",
    )
