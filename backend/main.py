import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from sqlalchemy import text

sys.path.append(str(Path(__file__).resolve().parent.parent / "ml"))
from rank_machines import engine, rank_machines

app = FastAPI(title="FactoryGuard AI")


def fetch(sql):
    with engine.connect() as db:
        return [dict(row) for row in db.execute(text(sql)).mappings()]


@app.get("/machines/risk")
def machine_risk():
    return rank_machines()


@app.get("/inventory")
def get_inventory():
    return fetch("SELECT part_name, quantity, reorder_level FROM inventory")


@app.get("/maintenance/tickets")
def get_tickets():
    return fetch("SELECT id, machine_id, description, status "
                 "FROM maintenance_tickets ORDER BY id")


@app.post("/maintenance/tickets/{ticket_id}/approve")
def approve(ticket_id: int):
    with engine.begin() as db:
        result = db.execute(text(
            "UPDATE maintenance_tickets SET status = 'APPROVED' "
            "WHERE id = :i AND status = 'PENDING_APPROVAL'"), {"i": ticket_id})
        if result.rowcount == 0:
            raise HTTPException(404, "No pending ticket with that ID")
        db.execute(text("INSERT INTO audit_logs (action) VALUES (:a)"),
                   {"a": f"Ticket {ticket_id} approved"})
    return {"ticket_id": ticket_id, "status": "APPROVED"}

@app.get("/machines/{machine_id}/readings")
def readings(machine_id: str):
    query = text("SELECT recorded_at, torque, rotational_speed, tool_wear "
                 "FROM sensor_readings WHERE machine_id = :m ORDER BY recorded_at")
    with engine.connect() as db:
        return [dict(r) for r in db.execute(query, {"m": machine_id}).mappings()]