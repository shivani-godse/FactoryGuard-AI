import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, MetaData,
                        String, Table, Text, create_engine, func, select)
from sqlalchemy.engine import URL

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
engine = create_engine(URL.create(
    "postgresql+psycopg", username="postgres", password=os.environ["DB_PASSWORD"],
    host=os.getenv("DB_HOST", "localhost"), port=5432, database="factoryguard"))
meta = MetaData()

def table(name, *cols):
    return Table(name, meta, Column("id", Integer, primary_key=True), *cols,
                 Column("created_at", DateTime, server_default=func.now()))

def machine_fk():
    return Column("machine_id", String(10), ForeignKey("machines.machine_id"), nullable=False)

machines = table("machines", Column("machine_id", String(10), unique=True, nullable=False),
                 Column("type", String(1)), Column("location", String(50)))
readings = table("sensor_readings", machine_fk(), Column("recorded_at", DateTime),
                 Column("air_temperature", Float), Column("process_temperature", Float),
                 Column("rotational_speed", Float), Column("torque", Float),
                 Column("tool_wear", Float))
records = table("maintenance_records", machine_fk(), Column("description", Text))
inventory = table("inventory", Column("part_name", String(100)), Column("quantity", Integer),
                  Column("reorder_level", Integer))
tickets = table("maintenance_tickets", machine_fk(), Column("description", Text),
                Column("status", String(20), server_default="PENDING"))
users = table("users", Column("username", String(50), unique=True), Column("role", String(30)))
logs = table("audit_logs", Column("action", Text))

# Warning: running this again resets these tables
meta.drop_all(engine)
meta.create_all(engine)

random.seed(42)
start = datetime.now() - timedelta(hours=23)
ids = [f"M{n}" for n in range(101, 111)]

with engine.begin() as db:
    db.execute(machines.insert(), [{"machine_id": m, "type": "L", "location": "Line 1"} for m in ids])
    for m in ids:
        base_wear = 187 if m == "M104" else random.randint(20, 150)
        for h in range(24):
            drift = h / 23 if m == "M104" else 0
            db.execute(readings.insert().values(
                machine_id=m, recorded_at=start + timedelta(hours=h),
                air_temperature=299 + 3 * drift + random.uniform(-0.2, 0.2),
                process_temperature=309 + 1.5 * drift + random.uniform(-0.2, 0.2),
                rotational_speed=1500 - 150 * drift + random.uniform(-20, 20),
                torque=42 + 20 * drift + random.uniform(-1, 1),
                tool_wear=base_wear + h))
    db.execute(records.insert().values(machine_id="M104", description="Tool replaced, spindle inspected"))
    db.execute(inventory.insert(), [
        {"part_name": "Cutting tool", "quantity": 4, "reorder_level": 5},
        {"part_name": "Spindle bearing", "quantity": 2, "reorder_level": 2},
        {"part_name": "Cooling fan", "quantity": 6, "reorder_level": 3}])
    for t in [machines, readings, records, inventory]:
        print(t.name, db.scalar(select(func.count()).select_from(t)))