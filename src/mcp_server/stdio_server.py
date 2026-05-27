"""MCP server entry point — stdio transport.

Run with:
    uv run python src/mcp_server/stdio_server.py

Use this transport when connecting from MCP clients that spawn the
server as a subprocess (Claude Desktop, Cursor, etc.).
"""

from src.mcp_server.server import build_mcp

if __name__ == "__main__":
    # Important to swith banner off show_banner=False as it broke stdio somehow
    build_mcp().run(transport="stdio", show_banner=False)
