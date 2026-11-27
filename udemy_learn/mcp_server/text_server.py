"""Streamable HTTP MCP server for text utilities."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("text-utilities", port=8001)


@mcp.tool()
def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


@mcp.prompt()
def count_words_prompt(text: str) -> list[dict[str, str]]:
    """Create a prompt that asks the assistant to count words using the tool."""
    return [
        {
            "role": "user",
            "content": (
                "Count the whitespace-separated words in the text below. "
                "Use the count_words tool and report the resulting count.\n\n"
                f"Text:\n{text}"
            ),
        }
    ]


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
