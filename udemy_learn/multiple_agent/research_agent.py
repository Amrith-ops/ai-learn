import asyncio
from udemy_learn.utils.assistant import generate_assistant_reply
from google.genai import Client

def research_agent_prompt(task:str) -> str:
    return f"""
    You are a research agent
    Your job is to research the following task
    Task:
    {task}
    Provide:
        1. Important concepts
        2. Key facts
        3. Relevant examples
    Keep the response concise and useful for another AI agent
"""

async def research_worker(task: str,client: Client,model:str) -> str:
    research_prompt = research_agent_prompt(task)
    research_agent_result = await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages= [{"role":"user","content": research_prompt}],
        system_instruction= "You are a research agent"
    )
    return research_agent_result