import asyncio
import sys
from pathlib import Path
import pytest
from fastmcp import Client

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "ml"))
sys.path.append(str(ROOT / "mcp_servers"))
from predict import predict_failure
from machine_server import mcp as machine
from maintenance_server import mcp as maintenance


def reading(air, process, speed, torque, wear):
    return {"Type": "L", "Air temperature": air, "Process temperature": process,
            "Rotational speed": speed, "Torque": torque, "Tool wear": wear}


def test_worn_machine_is_high_risk():
    result = predict_failure("T1", reading(302, 310.5, 1350, 62, 210))
    assert result["risk_level"] == "HIGH"


def test_normal_machine_is_low_risk():
    result = predict_failure("T2", reading(299, 309, 1500, 42, 50))
    assert result["risk_level"] == "LOW"


def test_unknown_machine_is_rejected():
    async def run():
        async with Client(machine) as client:
            await client.call_tool("predict_machine_failure", {"machine_id": "M999"})

    with pytest.raises(Exception):
        asyncio.run(run())


def test_agent_cannot_approve_tickets():
    async def run():
        async with Client(maintenance) as client:
            return [tool.name for tool in await client.list_tools()]

    assert asyncio.run(run()) == ["create_maintenance_ticket"]