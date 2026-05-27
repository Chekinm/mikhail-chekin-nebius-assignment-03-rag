"""Quick smoke test against the stdio MCP server."""

import asyncio
import sys

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def main() -> None:
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "src.mcp_server.stdio_server"],
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        print(f"Tools ({len(tools)}):")
        for t in tools:
            print(f"  - {t.name}")

        print("\n--- get_dataset_stats ---")
        result = await client.call_tool("get_dataset_stats", {})
        print(result.data)

        print("\n--- search_by_keywords(keywords='money back') ---")
        result = await client.call_tool("search_by_keywords", {"keywords": "money back", "limit": 2})
        print(f"total_matching: {result.data['total_matching']}")
        print(f"returned: {result.data['returned']}")


if __name__ == "__main__":
    asyncio.run(main())
