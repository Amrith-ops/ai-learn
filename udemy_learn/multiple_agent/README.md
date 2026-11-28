# Multiple-agent workflow notes

## Compared with the advanced-agent workflow

The advanced-agent workflow uses task decomposition, MCP tool discovery and
execution, observations, and retrieved conversation memory. It can also answer
directly when no external action is needed.

The `multiple_agent` workflow does not use MCP tools or retrieve RAG/memory
results. It still calls the Gemini model: separate worker functions handle
research, coding, and review.

## Current workflow

1. `run_multi_agent.py` loads configuration, creates the Gemini client, and
   passes the user's task to `manager_workflow`.
2. The manager prompt includes the current `AgentState`. The manager chooses
   the next step: research, coding, review, or finish.
3. During research, the general researcher, requirements analyst, and
   edge-case analyst run concurrently with `asyncio.gather`. Their findings are
   combined and saved in state.
4. The coding worker receives the task, combined research, and any reviewer
   feedback. On its first run, there is no feedback yet.
5. The reviewer receives the task and generated code. It returns JSON with a
   `status` (`approved` or `needs_revision`) and `feedback`; the review worker
   parses that JSON into a dictionary.
6. If the review needs revision, the manager can send the task back through
   coding and review, with the feedback passed to the coding worker. Once the
   review is approved, the manager can finish.
7. The workflow returns research, coding, and review results. The runner prints
   them in separate labeled sections.

The three research workers run in parallel because they independently analyze
the task. Coding and review remain sequential because reviewing depends on
generated code, and revisions depend on review feedback. The state stores the
task, combined research, code, review, feedback, and worker-name history. The
manager prompt sees the whole state, while each worker receives only the inputs
it needs.

### Current revision-loop caveat

The intended path for a rejected review is coding followed by another review.
However, the manager prompt also says not to select coding or review when those
state fields are already populated, which conflicts with that path. In addition,
updating the code does not clear the previous review. So the revision loop is an
intended behavior, but the current prompt/state transitions do not reliably
enforce it yet.

## Class-design learning

A class is like a small container for information and the actions that use that
information. For example, an `AgentState` remembers the task, research, code,
and review. Its methods update those values, and its properties let other code
read them.

### Class checklist

Ask these questions:

- **Does this thing need to remember information between operations?**
- **Do several related actions need to read or update that same information?**
- **Does it have steps such as starting, being used, and cleaning up?**
- **Do I need separate copies that keep their information independent?**

If one or more answers is yes, a class may be a good fit. This is a guide, not a
strict rule. You do not need a class just to group several functions.

If an operation only needs its inputs, does its work, and returns a result
without remembering anything, a regular function is often simpler.

For example, two `AgentState` instances keep separate task and result values.
That lets one workflow use its own state without changing another workflow's
state.

## My original notes (preserved)

```text
Workflow followed in this multiple agent approach is:
Compared to earlier module of advanced agent i didn't use MCP tools
or RAG in the pipeline so the earlier workflows were like:
User query --> create agent state --> create tasks using task decomposition agent
--> update the agent state with pending task list --> call the MCP registry -->
MCP registry maps which tool names are mapped to which MCP client connection
and also all list of available tools from all MCP servers --> send agent state
which consists of pending tasks + memory + user query + tools available +
observations to the planning agent --> planning agent picks next action i.e next
function or tool to be executed --> parser function picks up which function and
arguments to that function recommended by the planner agent and sends to tool_executor module --> tool executor checks the function name and picks mcp
client connection and call the MCP tool and fetches result --> this result is also know as observation is recorded in agent state --> next time planner agent
all of these observations, pending tasks in agent state to check which action to 
execute next

Present module workflow:
No MCP, NO RAG, no tools nothing
Agent state maintainence is present in this module as well
Agent loop is present in this module as well
Agent state is passed over to multiple agent prompts as an input
Manager agent decides which agent to execute next --> research agent does research on  a topic --> coding agent takes input from research agent or if the review is not-approved then it takes feedback from reviewer agent and modifies the code --> reviewer agent takes the coding result and reviews the code --> reviewer agent output state in agent state decide whether manager agent finishes the loop or continues to send it to coding agent or review agent

LLD learning:
    I have also learnt what is the criteria to create a Class i.e when to use a class and non-class i.e:
    Create a class when 
        1. multiple functions work on shared responsibility
        2. when multiple functions need to access the shared state
        3. when multiple function need to co-ordinate with each other using shared state
        4. when each object data needs to be isolated or independent
```
