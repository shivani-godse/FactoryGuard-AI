import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "ml"))
sys.path.append(str(ROOT / "agents"))
from rank_machines import engine, rank_machines
from supervisor import answer

app = FastAPI(title="FactoryGuard AI")


def fetch(sql, params=None):
    with engine.connect() as db:
        return [dict(row) for row in db.execute(text(sql), params or {}).mappings()]


@app.get("/machines/risk")
def machine_risk():
    return rank_machines()


@app.get("/machines/{machine_id}/readings")
def readings(machine_id: str):
    return fetch("SELECT recorded_at, torque, rotational_speed, tool_wear "
                 "FROM sensor_readings WHERE machine_id = :m ORDER BY recorded_at",
                 {"m": machine_id})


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


@app.post("/chat")
async def chat(question: str):
    return {"answer": await answer(question)}

@app.post("/maintenance/tickets")
def draft_ticket(machine_id: str, description: str):
    with engine.begin() as db:
        ticket_id = db.execute(text(
            "INSERT INTO maintenance_tickets (machine_id, description, status) "
            "VALUES (:m, :d, 'PENDING_APPROVAL') RETURNING id"),
            {"m": machine_id, "d": description}).scalar_one()
        db.execute(text("INSERT INTO audit_logs (action) VALUES (:a)"),
                   {"a": f"Ticket {ticket_id} drafted for {machine_id}"})
    return {"ticket_id": ticket_id}