Till now the AI agent architecture i have created using normal python functions, dictionaries, loops etc
The agent created already has:
    1. State
    2. Planner agent
    3. Tool execution
    4. Observations
    5. Loop
    6. Stopping condition
    7. Validation and parser for tool response
    8. Validation and parser for LLM response
    9. Final answer generation

Now let's see how Langgraph represents the same AI agent architecture i have built using normal python functions,loop, dictionaries as a framework. The AI agent architecture i have built without using any framework, will give me insight how the langgraph works behind the scenes.

Workflow i did till now:

User query -> create state -> task decomposition -> planner agent -> next action/tool recommended by planner agent -> execute the tool -> record the observation -> update the state with observation -> send it again to planner agent -> if task finished send to answer agent

So now in Langraph the workflow we did till now is represented as a graph.
In the graph, each component in workflow acts as a node for example task decomposition is a node, planner agent is a node, next action or tool is a node

Three concepts in the Langgraph are:
    1. State: this is equivalent to state i created in the AI architecture. This state travels through our workflow
    2. Node: a piece of work performed by workflow
    3. Edge: connection between nodes, which tells what happens next

A Node is a function which takes AgentState as input and returns updated AgentState as output
A Conditional Edge is a function which takes AgentState as input and returns a string which tells which route to go i,e continue or go to END node

Our existing agent built till           Langraph
now
================================================================================
1. State dictionary                     Graph State
2. Planner function                     Node
3. Tool execution                       Tool Node
4. if/else decision                     Conditional edge
5. While loop                           Graph cycle
6. Break                                END

## Graph workflow

The current graph is built in `graph_workflow/build_graph_workflow.py`:

```mermaid
flowchart TD
    START([START]) --> Planner[Planner]

    Planner --> PlannerRoute{routing_decision}
    PlannerRoute -->|FINISH| Answer[Answer]
    PlannerRoute -->|approval| Approval[Approval node<br/>interrupt]

    Approval --> ApprovalRoute{routing_approval}
    ApprovalRoute -->|approved| Tool[Execute tool]
    ApprovalRoute -->|rejected| Answer

    Tool --> ToolRoute{routing_stop_continue}
    ToolRoute -->|STOP: step limit reached| Answer
    ToolRoute -->|continue| Planner

    Answer --> END([END])
```

The diamonds represent the conditional-edge functions: `routing_decision`
chooses whether planning is finished, `routing_approval` routes the human
decision, and `routing_stop_continue` checks whether the step limit was reached.
The approval node pauses the graph and presents the tool name and arguments for
a human decision. An approved call goes to the tool node; a rejected call goes
directly to the answer node. After execution, the graph returns to the planner
unless the step limit has been reached. The answer node then completes the
graph.

The graph uses `InMemorySaver` as its checkpointer so it can retain state while
paused for approval. Invocations must include a `thread_id` and reuse the same
configuration when resuming the graph.

