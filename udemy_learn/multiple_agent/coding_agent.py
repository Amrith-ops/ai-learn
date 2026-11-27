import asyncio
from udemy_learn.utils.assistant import generate_assistant_reply
from google.genai import Client

def coding_agent_prompt(task:str, research_output: str) -> str:
    prompt = f"""
    You are a Coding Agent.
    
    Write Python code based on the task
    and research.
    
    Task:
    {task}
    
    Research:
    {research_output}
    
    Return:
    
    1. Short explanation
    2. Complete Python code
    """
    return prompt

async def coding_worker(task:str, research_output:str,client:Client, model:str) -> str:
    coding_prompt = coding_agent_prompt(task,research_output)
    coding_result = await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages=[{"role":"user","content": coding_prompt}],
        system_instruction= "You are coding agent"
    )
    return coding_result