import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "agents"))
from supervisor import supervisor

CASES = [
    ("Why did Machine 104 stop working?", "investigate"),
    ("Investigate M104", "investigate"),
    ("What maintenance does M102 need?", "investigate"),
    ("Diagnose the problem with M107", "investigate"),
    ("Something is wrong with machine 104, find the cause", "investigate"),
    ("Which machines are most likely to fail?", "risk"),
    ("What is the failure probability of M103?", "risk"),
    ("Rank the machines by risk", "risk"),
    ("Is M108 likely to break down?", "risk"),
    ("Which machine should I worry about first?", "risk"),
    ("Which spare parts are in stock?", "inventory"),
    ("Do we have any spindle bearings?", "inventory"),
    ("What is running low?", "inventory"),
    ("How many cooling fans are left?", "inventory"),
    ("How do I deal with overheating?", "knowledge"),
    ("What does the manual say about tool wear?", "knowledge"),
    ("What safety steps come before inspection?", "knowledge"),
    ("What causes high torque?", "knowledge"),
    ("What is the risk for M104 and do we have spare parts?", "risk,inventory"),
    ("How do I fix overheating, and are cooling fans available?", "knowledge,inventory"),
]

correct = 0

NEW_CASES = [
    ("Find out what is wrong with M109", "investigate"),
    ("Why is M101 behaving strangely?", "investigate"),
    ("What are the odds that M106 fails?", "risk"),
    ("List the riskiest machines", "risk"),
    ("Are we short of any parts?", "inventory"),
    ("Count of cutting tools available?", "inventory"),
    ("How should I handle a tool that is wearing out?", "knowledge"),
    ("What should I do if the process gets too hot?", "knowledge"),
    ("Show machine risks and the current stock", "risk,inventory"),
    ("How is high torque handled, and do we have bearings?", "knowledge,inventory"),
]

if "new" in sys.argv:
    CASES = NEW_CASES
    
for question, expected in CASES:
    plan = supervisor({"question": question})["plan"]
    ok = set(plan) == set(expected.split(","))
    correct += ok
    if not ok:
        print(f"MISS: {question}\n      expected {expected}, got {','.join(plan)}")

print(f"\nRouting accuracy: {correct}/{len(CASES)} ({correct / len(CASES):.0%})")