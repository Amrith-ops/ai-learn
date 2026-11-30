from typing import TypedDict


class GraphState(TypedDict, total=False):
    user_input: str
    actions: list[str]
    tasks: list[dict[str,str]]
    current_task: str = ""
    observations: list[dict[str,str | int]]
    memory: list[dict[str,str | float | None]]
    action: str
    results: list[str]
    finished: bool
    final_answer: str
    current_step: int
    max_step : int

 

