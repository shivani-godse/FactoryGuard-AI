import sys
from pathlib import Path
from fastmcp import FastMCP
from sqlalchemy import text

sys.path.append(str(Path(__file__).resolve().parent.parent / "ml"))
from rank_machines import engine

mcp = FastMCP("Maintenance Server")


@mcp.tool
def create_maintenance_ticket(machine_id: str, description: str) -> dict:
    """Draft a ticket. A human must approve it before work starts."""
    with engine.begin() as db:
        ticket_id = db.execute(text(
            "INSERT INTO maintenance_tickets (machine_id, description, status) "
            "VALUES (:m, :d, 'PENDING_APPROVAL') RETURNING id"),
            {"m": machine_id, "d": description}).scalar_one()
        db.execute(text("INSERT INTO audit_logs (action) VALUES (:a)"),
                   {"a": f"Ticket {ticket_id} drafted for {machine_id}"})
    return {"ticket_id": ticket_id, "status": "PENDING_APPROVAL"}


if __name__ == "__main__":
    mcp.run()