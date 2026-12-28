import asyncio
from fastmcp import Client
from inventory_server import mcp as inventory
from maintenance_server import mcp as maintenance


async def main():
    async with Client(inventory) as client:
        print((await client.call_tool("check_inventory", {})).data)
    async with Client(maintenance) as client:
        result = await client.call_tool("create_maintenance_ticket", {
            "machine_id": "M104", "description": "Inspect tool and spindle bearing"})
        print(result.data)


asyncio.run(main())