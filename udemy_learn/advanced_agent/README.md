# Advanced agent workflow

This design builds on the basic agent loop by giving the agent an explicit,
trackable task list. A user request is treated as a broader goal; the task
decomposer proposes smaller outcomes, and the planner chooses actions and tools
to make progress toward them.

## Workflow

```mermaid
flowchart TD
    A[User request] --> B[Task decomposer]
    B --> C[Create task list: pending tasks]
    C --> D[Registry discovers tools across MCP servers]
    D --> E{Any pending tasks?}
    E -- No --> L[Answer agent]
    E -- Yes --> F[Planner receives request, tasks, tools, history and results]
    F --> G[Select a task and the next action/tool]
    G --> H[Registry routes action to owning MCP server]
    H --> I[Record action, observation and intermediate result]
    I --> J{Is the selected task complete?}
    J -- No --> F
    J -- Yes --> K[Mark task completed]
    K --> E
    L --> M[Return a user-facing answer]
```

The registry combines tools from the configured MCP servers and keeps a mapping
from each unique tool name to its owning server session. The planner still
selects from the combined tool list; the registry uses that selected name to
dispatch the call. Duplicate tool names are rejected so a planner action cannot
be routed ambiguously.

The planner loop may need several actions to complete one task. An observation
is the result of an individual action; a task should be marked complete only
when its intended outcome has been achieved. The answer agent then turns the
request, completed tasks, action/observation history, and intermediate results
into a clear response.

Tool calls are retried up to three total attempts for transient MCP timeouts and
transport failures, with a short backoff between attempts. Tool results marked
as errors are not replayed automatically; they are recorded as observations so
the planner can use the failure evidence. Observations report the number of
attempts; after the retry limit is exhausted, the planner marks the task failed
instead of requesting another trial of that call.

## Agent state ownership

The LLMs return decisions and proposed task data; they do not mutate
`AgentState` directly. Python validates those responses, executes tool calls,
and applies the resulting state changes.

| `AgentState` field | LLM responsibility | Python responsibility |
| --- | --- | --- |
| `user_input` | Uses the request as context. | Receives the user's request and initializes the state with it. |
| `memory` | Uses relevant prior requests and responses as supporting context. | Stores up to three similar database records before task decomposition. |
| `tasks` | The task decomposer proposes task descriptions only when a request needs multiple actionable outcomes. | Validates and stores tasks as `pending`; a direct-answer decision finishes without creating tasks or entering the planner loop. |
| `current_task` | Selects which pending task to work on. | Copies the selected task from the validated planner response into the state. |
| `actions` | Selects the next tool and arguments. | Executes the selected tool call and records its action string. |
| `observations` | Uses prior observations when choosing what to do next. | Records the parsed tool result, or the final execution error after retries. |
| `results` | Provides a reason when it reports a task completed or failed. | Appends tool observations and task-status reasons. Tool observations are currently also stored in `observations`. |
| `current_step` | — | Increments before each planned tool action. Internal retries do not each create a separate step. |
| `max_steps` | — | Sets the step limit when creating the state. |
| `finished`, `final_answer` | The task decomposer answers directly when no task loop is needed; otherwise the answer agent responds after tool execution. | Stores the answer in `final_answer` and marks the run `finished`. |

In short, task completion is an LLM judgment based on the recorded evidence;
Python validates and records that judgment but does not independently verify
the task's outcome.

## Planned capabilities

The database bootstrap and record helpers are implemented. The advanced agent
loads up to three semantically similar records into `AgentState.memory` and
includes them in the task-decomposition prompt. Automatically saving each
conversation turn and using retrieved memory in other request paths remain
planned.

### Persistent conversation memory

- Automatically save conversation turns and generate/store their embeddings
  across application runs in a local SQLite store.
- Use retrieved relevant context in other LLM prompts, not only task
  decomposition, rather than relying only on in-memory conversation history.
- Treat retrieved memories as supporting context: prefer the current request
  and current tool observations when they conflict with older information.

### Route requests that do not need tools

Add a routing decision before task decomposition:

| Request kind | Intended route |
| --- | --- |
| Greeting, conversational question, or general-knowledge request answerable without tools | Answer directly using the current conversation and relevant retrieved memories. Skip task decomposition, planner calls, and MCP tool discovery. |
| Request needing one or more external actions | Discover available tools and use the appropriate single-step or advanced agent workflow. |

The router should select the direct-answer route when no tool is needed. The
task decomposer and planner should only run for requests that require actions;
the planner must select from discovered tools and must not invent tool names.

## Why decompose a request into tasks?

Tasks and actions serve different purposes:

- **A task describes an outcome** that contributes to the user's broader goal.
- **An action describes a concrete next step**, often a tool call, that can help
  achieve an outcome.

For example, “compare two cities' weather” could be decomposed into “get the
weather for city A,” “get the weather for city B,” and “compare the results.”
The planner can choose the specific weather tool calls and decide whether it
needs another action based on the observations it gets back.

An explicit task list can help the agent:

- Keep track of multi-part requests and avoid forgetting a requirement.
- Make progress visible and distinguish unfinished work from completed work.
- Re-plan a task when a tool result is missing, unexpected, or insufficient.
- Check whether it has enough information before composing the final answer.

The task decomposer is not valuable merely because it turns a request into
English sentences. Its value is in producing useful, checkable outcomes that
guide planning and provide a way to track progress. If tasks are vague,
duplicated, or not checked against results, decomposition adds overhead without
improving the agent. A simple request may not need a separate decomposition
step at all; the planner can handle it directly.

Tasks are a plan, not an immutable script. The planner should be able to revise
or split a task when observations show that the original plan is insufficient.

## Updating a task dictionary

If `agent_state.tasks` contains dictionaries, iterating over it gives you
references to the dictionary objects stored in the list. For example:

```python
for task in agent_state.tasks:
    if task["task"] == current_task:
        task["state"] = "completed"
```

This changes the dictionary in the list directly; deleting it and appending a
replacement is not necessary. More precisely, Python passes object references
by assignment. The loop variable `task` and the list element refer to the same
mutable dictionary object, so changing one of its values is visible through
the list. Reassigning `task` itself, such as `task = { ... }`, would only bind
the local variable to a different object and would not replace the list item.

## Custom workflow code and framework equivalents

The examples below use common LangGraph and LangChain concepts; exact APIs vary
by framework and version. Frameworks provide reusable mechanisms, while the
application still defines the policies and behavior.

| Custom implementation in this project | Common framework equivalent | Decisions that remain application-specific |
| --- | --- | --- |
| Request classification and the `Finish` or `CreateTasks` response in the advanced task decomposer | Router node and conditional graph edges | Which requests need tools, when to finish, and how many tasks to create |
| `AgentState` and the advanced execution loop | Graph state, nodes, transitions, and checkpointing | Which state to track, task lifecycle rules, and step limits |
| JSON response mode and manual validation of decomposer and planner output | Structured output, JSON schema, and Pydantic validation | Required keys, valid task states, and domain-specific invariants |
| MCP tool discovery, execution, result parsing, and retries | Tool adapters, MCP integrations, and retry policies | Tool permissions, retryable error types, attempt limits, and how failures affect tasks |
| SQLite conversation records, embeddings, and similarity search | Checkpointers, vector stores, and retrievers | What to store, similarity thresholds, which records are relevant, and how memory affects answers |
| Final answer generation and workflow logging | Final-response node, callbacks, and tracing integrations | Answer style, evidence requirements, and useful workflow events |

These are equivalents, not automatic replacements. For example, a framework can
retry a failed tool call, but the application must decide whether that error is
transient and what to do when retries are exhausted.

The advanced loop can return a direct answer without entering its planner/MCP
loop. However, the current main conversation route still sends `single-step`
requests to the LLM + MCP workflow, including requests classified as not
needing a tool. A separate direct-answer route in the main conversation remains
to be implemented.
