from typing import TypedDict
from typing import Any


class GraphState(TypedDict, total=False):
    user_input: str
    actions: list[str]
    tasks: list[dict[str,str]]
    current_task: str = ""
    observations: list[dict[str,str | int]]
    memory: list[dict[str,str | float | None]]
    action: str
    action_arguments: dict[str, Any]
    results: list[str]
    finished: bool
    final_answer: str
    current_step: int
    max_steps: int
    is_approved: bool

 

