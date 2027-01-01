import asyncio
import sys
from pathlib import Path
from typing import TypedDict
import ollama
from fastmcp import Client
from langgraph.graph import END, START, StateGraph
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "mcp_servers"))
from machine_server import mcp as machine
from inventory_server import mcp as inventory
from maintenance_server import mcp as maintenance


class State(TypedDict, total=False):
    machine_id: str
    trend: str
    prediction: dict
    manual: str
    stock: list
    report: str
    sources: list


async def call(server, tool, args):
    async with Client(server) as client:
        return (await client.call_tool(tool, args)).data


async def monitoring(state):
    rows = await call(machine, "get_sensor_readings",
                      {"machine_id": state["machine_id"], "limit": 24})
    new, old = rows[0], rows[-1]
    keys = ["torque", "rotational_speed", "process_temperature", "tool_wear"]
    return {"trend": ", ".join(
        f"{k}: {float(old[k]):.1f} -> {float(new[k]):.1f}" for k in keys)}


async def prediction(state):
    return {"prediction": await call(
        machine, "predict_machine_failure", {"machine_id": state["machine_id"]})}


async def knowledge(state):
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    client = QdrantClient(path=str(ROOT / "qdrant_data"))
    hits = client.query_points(
        "manuals", query=embedder.encode(state["trend"], normalize_embeddings=True).tolist(),
        limit=2).points
    client.close()
    return {"manual": "\n\n".join(h.payload["text"] for h in hits),
            "sources": [f"{h.payload['source']}: {h.payload['text'].splitlines()[0]}"
                        for h in hits]}

async def planning(state):
    stock = await call(inventory, "check_inventory", {})
    rows = await call(machine, "get_sensor_readings",
                      {"machine_id": state["machine_id"], "limit": 1})

    # Limits are decided by code, not by the LLM
    wear = float(rows[0]["tool_wear"])
    if wear >= 210:
        wear_status = "Replacement limit (210 min) reached: replace the tool."
    elif wear >= 180:
        wear_status = "Inspection limit (180 min) passed: inspect the tool."
    else:
        wear_status = "Below the inspection limit (180 min)."

    manual = "\n\n".join(p for p in state["manual"].split("\n\n")
                         if not p.startswith("Tool wear"))
    trend = state["trend"].split(", tool_wear")[0]

    reply = ollama.chat(model="qwen3.5:4b", think=False, messages=[
        {"role": "system", "content":
            "List possible causes and actions using only the data given. "
            "Do not mention tool wear limits, replacement timing or spare stock. "
            "Keep it short."},
        {"role": "user", "content": f"Trend: {trend}\nManual:\n{manual}"}])

    stock_lines = "\n".join(
        f"- {s['part_name']}: {s['quantity']} in stock, reorder level "
        f"{s['reorder_level']} ({'LOW' if s['low_stock'] else 'OK'})" for s in stock)
    report = (f"**{state['machine_id']}: {state['prediction']['risk_level']} risk "
              f"({state['prediction']['failure_probability']:.1%})**\n\n"
              f"**Tool wear:** {wear:.0f} min. {wear_status}\n\n"
              f"{reply.message.content}\n\n**Spare parts**\n\n{stock_lines}")
    return {"stock": stock, "report": report}


def route(state):
    return END if state["prediction"]["risk_level"] == "LOW" else "knowledge"


graph = StateGraph(State)
for node in [monitoring, prediction, knowledge, planning]:
    graph.add_node(node.__name__, node)
graph.add_edge(START, "monitoring")
graph.add_edge("monitoring", "prediction")
graph.add_conditional_edges("prediction", route, ["knowledge", END])
graph.add_edge("knowledge", "planning")
graph.add_edge("planning", END)
app = graph.compile()


async def main():
    state = await app.ainvoke({"machine_id": "M104"})
    if "report" not in state:
        return print("Low risk. No action needed.")
    print("SAFETY FIRST: Stop the machine and apply lockout/tagout before any inspection.\n")
    print(state["report"])
    if input("\nDraft a maintenance ticket? (yes/no): ").strip().lower() == "yes":
        ticket = await call(maintenance, "create_maintenance_ticket", {
            "machine_id": state["machine_id"],
            "description": "Inspect tool and spindle bearing"})
        print("Ticket drafted. Approve it in the dashboard:", ticket)
    else:
        print("No ticket created.")


if __name__ == "__main__":
    asyncio.run(main())