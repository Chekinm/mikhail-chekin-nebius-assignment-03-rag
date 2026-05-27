"""Quick smoke test against the running MCP HTTP server."""

import asyncio

from fastmcp import Client


async def main() -> None:
    async with Client("http://127.0.0.1:8765/sse") as client:
        tools = await client.list_tools()
        print(f"Tools ({len(tools)}):")
        for t in tools:
            print(f"  - {t.name}")

        print("\n--- get_dataset_stats ---")
        result = await client.call_tool("get_dataset_stats", {})
        print(result)

        print("\n--- list_categories ---")
        result = await client.call_tool("list_categories", {})
        print(result)

        print("\n--- count_rows(category='REFUND') ---")
        result = await client.call_tool("count_rows", {"category": "REFUND"})
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
