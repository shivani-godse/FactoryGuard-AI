import sys
from pathlib import Path
import pandas as pd
from fastmcp import FastMCP
from sqlalchemy import text

sys.path.append(str(Path(__file__).resolve().parent.parent / "ml"))
from rank_machines import engine, rank_machines

mcp = FastMCP("Machine Server")


@mcp.tool
def get_sensor_readings(machine_id: str, limit: int = 5) -> list[dict]:
    """Get the latest sensor readings for a machine."""
    query = text("SELECT * FROM sensor_readings WHERE machine_id = :m "
                 "ORDER BY recorded_at DESC LIMIT :n")
    df = pd.read_sql(query, engine, params={"m": machine_id, "n": max(1, min(limit, 24))})
    if df.empty:
        raise ValueError(f"No readings for machine {machine_id}")
    return df.astype(str).to_dict("records")


@mcp.tool
def predict_machine_failure(machine_id: str) -> dict:
    """Predict failure risk from a machine's latest reading."""
    for result in rank_machines():
        if result["machine_id"] == machine_id:
            return result
    raise ValueError(f"Unknown machine {machine_id}")


if __name__ == "__main__":
    mcp.run()