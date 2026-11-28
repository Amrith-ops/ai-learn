import asyncio
import json
from udemy_learn.utils.assistant import generate_assistant_reply
from google.genai import Client

def review_agent_prompt(task: str, code_op: str) -> str:
    prompt = f"""
    You are a Reviewer Agent.
    
    Review the following solution.
    
    Task:
    {task}
    
    Solution:
    {code_op}
    
    Check:
    
    1. Correctness
    2. Python syntax
    3. Logic
    4. Missing issues
    5. Possible improvements
    6. Edge cases missed
    
    Return response only in json format. 
    Use exactly this format:

    {{
        "status": "approved",
        "feedback": "The solution is correct."
    }}

    OR:

    {{
        "status": "needs_revision",
        "feedback": "Explain what needs to be changed."
    }}

    Use "approved" only when the solution
    is acceptable.

    Use "needs_revision" when the solution
    requires a correction.

    """
    return prompt

def parse_review_agent_result(result: str) -> dict[str,str]:
    json_result = json.loads(result)
    return json_result

async def review_worker(task:str, research_output:str,client:Client, model:str) -> str:
    review_prompt = review_agent_prompt(task,research_output)
    coding_result = await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages=[{"role":"user","content": review_prompt}],
        system_instruction= "You are coding review agent"
    )
    print(f"Review agent result : {coding_result}")
    return parse_review_agent_result(coding_result)