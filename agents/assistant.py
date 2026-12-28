import re
import ollama
from workflow import app as investigation, call, inventory, knowledge
from rank_machines import rank_machines

SAFETY = "SAFETY FIRST: Stop the machine and apply lockout/tagout before any inspection."


async def answer(question: str) -> str:
    q = question.lower()
    machine = re.search(r"\bm\d{3}\b", q)

    if machine:
        machine_id = machine.group().upper()
        if machine_id not in [r["machine_id"] for r in rank_machines()]:
            return f"I have no machine called {machine_id}."
        state = await investigation.ainvoke({"machine_id": machine_id})
        if "report" not in state:
            return f"{machine_id} is low risk: {state['prediction']}"
        return f"{SAFETY}\n\n{state['report']}"

    if any(w in q for w in ["stock", "inventory", "spare"]):
        stock = await call(inventory, "check_inventory", {})
        return "\n".join(f"- {s['part_name']}: {s['quantity']}"
                         f"{' (low)' if s['low_stock'] else ''}" for s in stock)

    if "risk" in q:
        return "\n".join(f"- {r['machine_id']}: {r['failure_probability']:.1%} "
                         f"({r['risk_level']})" for r in rank_machines()[:3])

    found = await knowledge({"trend": question})
    reply = ollama.chat(model="qwen3.5:4b", think=False, messages=[
        {"role": "system", "content":
            "Answer only from the manual text. If the answer is not there, say so."},
        {"role": "user", "content": f"Manual:\n{found['manual']}\n\nQuestion: {question}"}])
    return f"{SAFETY}\n\n{reply.message.content}"