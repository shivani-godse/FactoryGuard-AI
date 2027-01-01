import asyncio
import re
from typing import TypedDict
import ollama
from langgraph.graph import END, START, StateGraph
from workflow import app as investigation, call, inventory, knowledge
from rank_machines import rank_machines

SAFETY = "SAFETY FIRST: Stop the machine and apply lockout/tagout before any inspection."

PROMPT = """You route factory maintenance questions to agents.
investigate: ONLY to diagnose a specific machine: why it failed or stopped, what is wrong with it, or what maintenance it needs. Includes spare stock, so do not add inventory.
risk: how likely machines are to fail, or ranking them
inventory: spare part stock
knowledge: general how-to, cause or safety questions with no specific machine
Questions only about likelihood of failure are risk, not investigate.
How-to questions with no machine are knowledge, not investigate.
Reply with only the agent names needed, separated by commas."""


class State(TypedDict):
    question: str
    machine_id: str
    plan: list
    used: list
    outputs: list


def supervisor(state):
    reply = ollama.chat(model="qwen3.5:4b", think=False,
                        options={"temperature": 0}, messages=[
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": state["question"]}])
    text = reply.message.content.lower()
    plan = [a for a in ["investigate", "risk", "inventory", "knowledge"] if a in text]
    return {"plan": plan or ["knowledge"]}


def done(state, name, output):
    return {"plan": state["plan"][1:], "used": state["used"] + [name],
            "outputs": state["outputs"] + [output]}


async def investigate_agent(state):
    machine_id = state["machine_id"]
    if not machine_id:
        return done(state, "investigate", "Which machine? For example, M104.")
    result = await investigation.ainvoke({"machine_id": machine_id})
    update = done(state, "investigate", result.get(
        "report", f"{machine_id} is low risk. No action needed."))
    # The full report already contains risk and stock
    if "report" in result:
        update["plan"] = [a for a in update["plan"]
                          if a not in ("risk", "inventory")]
    return update


def risk_agent(state):
    ranking = rank_machines()
    if state["machine_id"]:
        ranking = [r for r in ranking if r["machine_id"] == state["machine_id"]]
    return done(state, "risk", "\n".join(
        f"- {r['machine_id']}: {r['failure_probability']:.1%} ({r['risk_level']})"
        for r in ranking[:3]))


async def inventory_agent(state):
    stock = await call(inventory, "check_inventory", {})
    return done(state, "inventory", "\n".join(
        f"- {s['part_name']}: {s['quantity']}{' (low)' if s['low_stock'] else ''}"
        for s in stock))


async def knowledge_agent(state):
    found = await knowledge({"trend": state["question"]})
    reply = ollama.chat(model="qwen3.5:4b", think=False, messages=[
        {"role": "system", "content":
            "Answer only from the manual text. If the answer is not there, say so."},
        {"role": "user", "content":
            f"Manual:\n{found['manual']}\n\nQuestion: {state['question']}"}])
    return done(state, "knowledge", reply.message.content
                + "\n\nRetrieved from: " + "; ".join(found["sources"]))


def next_agent(state):
    return state["plan"][0] if state["plan"] else END


agents = {"investigate": investigate_agent, "risk": risk_agent,
          "inventory": inventory_agent, "knowledge": knowledge_agent}

graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", next_agent, [*agents, END])
for name, agent in agents.items():
    graph.add_node(name, agent)
    graph.add_conditional_edges(name, next_agent, [*agents, END])
app = graph.compile()


async def answer(question: str) -> str:
    match = re.search(r"\b(?:m|machine\s*#?\s*)(\d{3})\b", question.lower())
    machine_id = f"M{match.group(1)}" if match else ""
    if machine_id and machine_id not in [r["machine_id"] for r in rank_machines()]:
        return f"I have no machine called {machine_id}."
    state = await app.ainvoke({"question": question, "machine_id": machine_id,
                               "plan": [], "used": [], "outputs": []})
    parts = state["outputs"]
    if {"investigate", "knowledge"} & set(state["used"]):
        parts = [SAFETY] + parts
    return "\n\n".join(parts) + f"\n\n*Agents used: {', '.join(state['used'])}*"


if __name__ == "__main__":
    print(asyncio.run(answer(input("Question: "))))