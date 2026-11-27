from google.genai import Client
from google import genai
from udemy_learn.config.config import load_config_env
from udemy_learn.multiple_agent.manager_agent import manager_workflow


def print_final_result(result: dict[str, str]) -> None:
    """Print the completed worker outputs in labeled sections."""
    sections = (
        ("Research", "research"),
        ("Code", "coding"),
        ("Review", "review"),
    )
    print("\n" + "=" * 72)
    print("FINAL RESULT")
    for title, key in sections:
        print(f"\n{title}\n{'-' * len(title)}")
        print(result[key])
    print("=" * 72)


async def run_multi_agent_loop(
    task: str,
    client: Client,
    model: str,
) -> dict[str, str]:
    final_result = await manager_workflow(
        task,
        client,
        model,
    )
    return final_result


async def main() -> dict[str, str]:
    """Load runtime configuration and start the terminal conversation."""
    settings = load_config_env()
    # initialize_db()
    if not settings.api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

    client = genai.Client(api_key=settings.api_key)
    user_input = input("\nYou : ")
    final_result = await run_multi_agent_loop(
        user_input,
        client,
        settings.model,
    )
    print_final_result(final_result)
    return final_result