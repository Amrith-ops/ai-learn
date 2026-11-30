import asyncio
import sys
from pathlib import Path
from google import genai
from udemy_learn.config.config import load_config_env
from udemy_learn.langgraph_d16.graph_workflow.graph_workflow_run import runner
if __package__ in {None, ""}:
    # Direct file execution starts with udemy_learn/ on sys.path, so add the
    # repository root to make the package imports work in that mode too.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

async def main():
    settings = load_config_env()
    if not settings.api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

    client = genai.Client(api_key=settings.api_key)
    user_request = input("User:")
    result = await runner(user_request, client,settings.model)

if __name__ == "__main__":
    asyncio.run(main())