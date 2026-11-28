import asyncio
from google.genai import Client
from udemy_learn.multiple_agent.state import AgentState, ReviewResult
from udemy_learn.multiple_agent.coding_agent import coding_worker
from udemy_learn.multiple_agent.edge_case_agent import edge_case_worker
from udemy_learn.multiple_agent.research_agent import research_worker
from udemy_learn.multiple_agent.requirements_agent import requirements_worker
from udemy_learn.multiple_agent.reviewer_agent import review_worker
from udemy_learn.utils.assistant import generate_assistant_reply

MAX_REVISIONS = 3


async def parallel_research(task: str, client: Client, model: str) -> str:
    research, requirements, edge_cases = await asyncio.gather(
        research_worker(task, client, model),
        requirements_worker(task, client, model),
        edge_case_worker(task, client, model),
    )
    return (
        "General research:\n"
        f"{research}\n\n"
        "Requirements analysis:\n"
        f"{requirements}\n\n"
        "Edge-case analysis:\n"
        f"{edge_cases}"
    )


def manager_prompt(state: AgentState) -> str:
    prompt = f"""
    You are the Manager Agent in a multi-agent system.
    
    Your ONLY responsibility is to decide which worker should execute NEXT
    based on the current state.
    
    Do NOT perform the task yourself.
    Do NOT explain your reasoning.
    Do NOT generate code.
    Do NOT generate research.
    Do NOT review anything.
    
    ========================
    ORIGINAL TASK
    ========================
    {state.task}
    
    ========================
    CURRENT STATE
    ========================
    
    Research:
    {state.research}
    
    Code:
    {state.code}
    
    Review:
    {state.review}
    
    Execution History:
    {state.history}

    Previous feedback:
    {state.feedback}

    Current revision count: 
    {state.revision_count}

    Maximum revision count:
    {MAX_REVISIONS}
    
    ========================
    AVAILABLE ACTIONS
    ========================
    
    research
    coding
    review
    finish
    
    ========================
    DECISION RULES
    ========================
    
    Follow these rules EXACTLY and in this order:
    
    1. If Research is empty: return research
    2. If a review exists with status "needs_revision", choose coding.
    3. Otherwise, if Code is empty: return coding
    
    4.  If code exists and there is no review,choose review.
    
    5. If the previous review requested revision and new code has been generated,
       choose review again.
    6. If the latest review status is "approved", choose finish.
    7. If the maximum revision count has reached, return finish
    
    IMPORTANT:
    - Never select research when Research is already available.
    - Never select coding when Code is already available.
    - Never select review when Review is already available.
    - Never select finish if Research, Code, or Review is empty.
    - Do not consider the contents of the fields when deciding whether
      they are complete. Only check whether they are empty or non-empty.
    - The Execution History is informational only. The current state has
      higher priority.
    
    ========================
    OUTPUT FORMAT
    ========================
    
    Return EXACTLY ONE word.
    
    Valid outputs are:
    
    research
    coding
    review
    finish
    
    Do not return:
    - explanations
    - sentences
    - markdown
    - backticks
    - punctuation
    - additional words
    
    Example:
    review
    """
    return prompt


async def manager_worker(state: AgentState, client: Client, model: str) -> str:
    manager_prompt_instr = manager_prompt(state)
    manager_result = await asyncio.to_thread(
        generate_assistant_reply,
        client,
        model,
        messages=[{"role":"user","content": manager_prompt_instr}],
        system_instruction="You are manager agent in multi-agent system"
    )
    return manager_result

async def manager_workflow(task: str, client: Client, model: str) -> dict[str, str]:
    state = AgentState()

    state.add_task(task)

    manager_result = ""
    research_result = ""
    coding_result = ""
    while(manager_result != "finish"):
        manager_result = (await manager_worker(state, client, model)).strip()
        print(f"Manager decided next agent to be : {manager_result}")
        if manager_result == "research":
            print("Executing research agents in parallel")
            research_result = await parallel_research(task, client, model)
            state.add_research(research_result)
            state.add_history("research")
            state.add_history("requirements")
            state.add_history("edge_cases")
        elif manager_result == "coding":
            print(f"Executing coding worker with research input")
            feedback_result = state.feedback
            if state.revision_count >= 5:
                break
            coding_result = await coding_worker(task,research_result,feedback_result,
                                                 client, model)
            state.add_code(coding_result)
            state.add_history("coding")
        elif manager_result == "review":
            print(f"Executing review worker with coding input: \n {coding_result}")
            review_result = await review_worker(task,coding_result, client, model)
            state.add_review(review_result)
            state.add_history("review")
            if state.review["status"] != "approved":
                state.add_feedback(review_result["feedback"])
    return {
        "research": state.research,
        "coding": state.code,
        "review": state.review,
    }

    
