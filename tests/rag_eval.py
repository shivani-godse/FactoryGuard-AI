from pathlib import Path
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CASES = [
    ("The machine won't switch on", "Motor does not start"),
    ("The machine is shaking badly", "Abnormal vibration"),
    ("I hear a grinding sound", "Unusual noise"),
    ("How do I check if a bearing is worn?", "Spindle bearing inspection"),
    ("How often should we grease it?", "Lubrication"),
    ("Cooling liquid flow is weak", "Coolant system"),
    ("What do I do before running it again after repair?", "Restart after maintenance"),
    ("How can I order a replacement part?", "Requesting spare parts"),
    ("Electricity went out during a job", "After a power failure"),
    ("It is getting too hot", "Overheating"),
    ("Torque is rising while speed falls", "High torque with low rotational speed"),
    ("What must I do before opening the machine?", "Safety"),
]

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path=str(ROOT / "qdrant_data"))
top1 = top2 = 0
for question, expected in CASES:
    hits = client.query_points("manuals", query=embedder.encode(
        question, normalize_embeddings=True).tolist(), limit=2).points
    titles = [h.payload["text"].splitlines()[0] for h in hits]
    top1 += titles[0] == expected
    top2 += expected in titles
    if titles[0] != expected:
        print(f"MISS: {question} -> {titles}")
client.close()
print(f"Top-1: {top1}/{len(CASES)}  Top-2: {top2}/{len(CASES)}")
