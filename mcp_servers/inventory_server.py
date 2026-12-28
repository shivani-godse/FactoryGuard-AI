import sys
from pathlib import Path
from fastmcp import FastMCP
from sqlalchemy import text

sys.path.append(str(Path(__file__).resolve().parent.parent / "ml"))
from rank_machines import engine

mcp = FastMCP("Inventory Server")


@mcp.tool
def check_inventory() -> list[dict]:
    """List spare parts and flag low stock."""
    query = text("SELECT part_name, quantity, reorder_level FROM inventory")
    with engine.connect() as db:
        return [{**row, "low_stock": row["quantity"] <= row["reorder_level"]}
                for row in db.execute(query).mappings()]


if __name__ == "__main__":
    mcp.run()