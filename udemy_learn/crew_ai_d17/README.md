Terminology:
1. Agent : represents who performs some work ex: research agent, coding agent etc
2. Task : represents what work needs to be performed. For example, "Write the python decorator code"
3. Crew: a group of agents who work together on a set of tasks, group of agents co-ordinate with each other
4. Process : it defines "How the work flows from one agent to another?"

## Memory

The crew enables memory with `memory=True` in `crew.py`. This is separate from
passing one task's output directly to another task: for example, the coding task
receives the research task's output as context, and the review task receives the
coding task's output.

Memory lets the crew reuse useful information beyond that direct task chain.
After a task, CrewAI extracts useful facts from its output and stores them; before
later tasks, it can retrieve relevant facts and add them as context. It does not
necessarily store every message or the full conversation.

The crew configures Ollama's `nomic-embed-text` model as its embedder. Embeddings
help find relevant stored facts by meaning (semantic search); the facts themselves
remain available as text. This supports reuse across tasks and, while the
CrewAI-backed memory storage is available, across runs.

## MCP tool

The researcher agent connects to the project's local streamable-HTTP MCP server
at `http://127.0.0.1:8000/mcp`. Only the `get_current_time` tool is exposed to
that agent, matching the research task's requirement to include the current
time.

Start the server from the repository root in a separate terminal before running
the crew:

```shell
python -m udemy_learn.mcp_server.server
```

The CrewAI run does not start or stop this server; it must remain available while
the crew is executing.

## Custom multi-agent workflow vs. CrewAI

The custom workflow in [`multiple_agent/manager_agent.py`](../multiple_agent/manager_agent.py)
and this CrewAI example both coordinate multiple agents, but put orchestration in
different places.

| Area | Custom multi-agent workflow | This CrewAI workflow |
| --- | --- | --- |
| Orchestration | The manager worker selects the next action using an explicit `AgentState`; the application runs the selected worker. | `Crew` declares the agents, tasks, and process. `Process.sequential` runs the configured research, coding, and review tasks in order. |
| State and context | Application code owns the shared state and decides which values each worker receives. Research workers run concurrently; coding can receive reviewer feedback. | Task `context` passes research output to coding and code output to review. CrewAI memory can additionally recall relevant facts from task outputs. |
| Review and revisions | The custom workflow intends to route rejected reviews back to coding, with a revision limit. In the current implementation, manager rules conflict with populated state, and the prompt says 3 revisions while the code checks for 5; the loop is not reliable yet. | The current sequential crew has no approval branch or reviewer-to-coder retry. Add explicit conditional orchestration (for example, a CrewAI Flow) and a revision cap if that behavior is required. |
| Logging | The workflow uses application-level `print()` statements, which can be replaced or extended with the logging approach the application needs. | `verbose=True` provides CrewAI execution output; production structured logging and monitoring may still need application-level setup. |
| LLM configuration | The application creates the provider client and passes it to workers. | CrewAI's `LLM` abstraction reduces provider-specific request code, but still needs a supported model name and applicable credentials/configuration. |
| External knowledge | Retrieval can be implemented directly in the workflow or exposed to workers as a tool. | `memory=True` manages CrewAI's own task-derived memory; it does not automatically search a separate, pre-existing ChromaDB collection. Query that store through a custom CrewAI tool, an MCP tool, or application-side retrieval whose results are passed as task context. MCP is optional. |

The custom approach offers direct control over state transitions and execution
policy, at the cost of implementing and maintaining that orchestration. CrewAI
reduces boilerplate for defining agents, tasks, context, and built-in memory, but
conditional business logic and integrations with external data stores still need
to be designed explicitly.