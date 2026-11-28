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