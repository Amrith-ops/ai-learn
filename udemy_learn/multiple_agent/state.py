"""Shared state for coordinating the multiple-agent workflow."""

from typing import TypedDict


class AgentStateValues(TypedDict):
    task: str
    research: str
    code: str
    review: str
    history: list[str]


class AgentState:
    def __init__(self) -> None:
        self._state: AgentStateValues = {
            "task": "",
            "research": "",
            "code": "",
            "review": "",
            "history": [],
        }

    def add_task(self, task: str) -> None:
        self._state["task"] = task

    def add_research(self, research: str) -> None:
        self._state["research"] = research

    def add_code(self, code: str) -> None:
        self._state["code"] = code

    def add_review(self, review: str) -> None:
        self._state["review"] = review
    def add_history(self, item:str) -> None:
        self._state["history"].append(item)

    @property
    def task(self) -> str:
        return self._state["task"]

    @property
    def research(self) -> str:
        return self._state["research"]

    @property
    def code(self) -> str:
        return self._state["code"]

    @property
    def review(self) -> str:
        return self._state["review"]

    @property
    def history(self) -> tuple[str, ...]:
        return tuple(self._state["history"])
    