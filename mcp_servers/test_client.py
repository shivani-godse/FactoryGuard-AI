import asyncio
from fastmcp import Client
from machine_server import mcp


async def main():
    async with Client(mcp) as client:
        print("Tools:", [t.name for t in await client.list_tools()])
        result = await client.call_tool("predict_machine_failure", {"machine_id": "M104"})
        print(result.data)


asyncio.run(main())