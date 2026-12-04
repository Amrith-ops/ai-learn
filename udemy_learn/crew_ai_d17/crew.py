from crewai import Crew, Process, Memory
from agents import (
    researcher,
    coder,
    reviewer
)
from tasks import (
    research_task,
    coding_task,
    review_task
)

crew = Crew(
    agents=[
        researcher,
        coder,
        reviewer
    ],
    tasks=[
        research_task,
        coding_task,
        review_task
    ],
    process=Process.sequential,
    memory=True,
    embedder={
        "provider": "ollama",
        "config": {
            "model_name": "nomic-embed-text",
            "url": "http://localhost:11434/api/embeddings"
        }
    },
    verbose=True
)
"""
Here the process is marked as sequential, which means that the tasks will be executed in the order they are defined. 
The crew will first execute the research task, then the coding task, and finally the review task. 
Each task will be executed by the corresponding agent defined in the agents list.

Let's say if the reviewer agent finds issues in the code produced by the coder agent, 
the crew will not automatically go back to the coder agent to fix those issues.

To implement a feedback loop where the reviewer can send the code back to the coder for revisions,
you would need to modify the crew's process to allow for iterative execution i.e process to be marked
as hierarchical i.e (Process.hierarchical). This would allow the crew to revisit previous tasks based on the output of subsequent tasks, 
enabling a more dynamic and interactive workflow.

"""