"""Streamable HTTP MCP server for text utilities."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("text-utilities", port=8001)


@mcp.tool()
def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
