Our Agent works when everything works well but what if:
    1. LLM is not available
    2. LLM request takes too long time
    3. A tool fails
    4. User provides invalid input
    5. Agent tried to access the file it should not
    6. Malicious document contains instruction
    7. Agent makes un-necessary calls to LLM

Production grade AI agent must follow these:
    1. Reliability
        - the system should be able to recover from temporary failures
    2. Security
        - agent should not automatically have unlimited/unrestricted access to
        everything
    3. Observability
        - we should be able to observe what the agent is doing
    4. Maintainability
        - Code should be organized properly
    5. Performance
        - We should avoid un-necessary work and un-necessary LLM calls

What are the components or modules which i came across which can be categorized:
    (Goal of creating folders/modules is to give each module a clear responsibility)
    1. Agent state - creating the agent state, adding or modifying each property, getting or reading each property in agent state (all of them can be categorized in agent state class or module)
    2. Parser functions -- everytime the LLM sends response it is sent in a string
    we need to convert into python object or fetch the data from LLM and convert into the necessary python object format for example storing key,values in dict or in list. Parse the tool or action and arguments recommended by LLM
    3. Validate LLM response function module -- this is responsible to validate whether the LLM is sending the response in the requested schema or not, or whether the response contains values which are not in range of expected values or LLM did not send the response at all etc.
    4. Validate MCP response module -- this module is responsible for checking whether the MCP is returning the error, or whether the response is in the field which we are expecting, what to send in response if the MCP response is empty
    5. Tool executor module -- calling tool present in the MCP server, retrying tool call multiple times with backoff, exponential backoff.
    What is Backoff ? -- it say when a LLM or any I/O call is failing and you are trying to re-connect don't try to reconnect immediately. Wait for some time before re-trying and then make a LLM or api call.
    Timeout -- sometimes LLM or other I/O call takes high amount of time, we don't want to wait forever hence we keep a timeout of few seconds meaning i need the response with in this much time.
    So three strategies here:
        1. Retrying
        2. Timeout
        3. Backoff
    6. config module -- configuration load from .env file
    7. MCP registry module -- MCP connection to tool name mapping, handling the connection lifecycle i.e connection creation, disconnection, tool discovery etc
    8. LLM layer or module -- all of the prompts or messages of different passes through one common function present for example in my case it is utils.assistant.py file has LLM call layer every agent research, coding, reviewer agents access this functionality
    9. Security layer -- 
        1.input validation :  i.e validation of user input checking whether user sent correct input or mallicious input or bigger size input etc
        2. Permissions check module : here we need to create a module which maps which agent can do which which action on a document or database or any other resource. For example, if agent has only reads access it shouldn't
        be allowed to delete the file even though it has made decision