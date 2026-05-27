"""MCP server entry point — HTTP (SSE) transport.

Run with:
    uv run python src/mcp_server/http_server.py

Listens on the host/port configured in `src.agent.config.settings`.
Use this transport for web-based MCP clients or for manual testing
with HTTP tools.
"""

from src.common.config import settings
from src.mcp_server.server import build_mcp

if __name__ == "__main__":
    build_mcp().run(
        transport="sse",
        host=settings.mcp_server_host,
        port=settings.mcp_server_port,
    )
