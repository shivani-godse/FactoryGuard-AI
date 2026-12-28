from pathlib import Path
import ollama
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
question = "M104 has high torque and dropping speed. What should I check?"

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path=str(ROOT / "qdrant_data"))
hits = client.query_points(
    "manuals", query=embedder.encode(question, normalize_embeddings=True).tolist(),
    limit=2).points
client.close()

context = "\n\n".join(h.payload["text"] for h in hits)
hits = [h for h in hits if h.score >= hits[0].score - 0.08]
manual = (ROOT / "manuals" / "machine_manual.md").read_text(encoding="utf-8")
safety = manual.split("## Safety")[1].split("\n## ")[0].strip()
reply = ollama.chat(model="qwen3.5:4b", think=False, messages=[
    {"role": "system", "content":
        "Answer only from the manual text provided. Include safety steps. "
        "Cite the section title. If the answer is not there, say so."},
    {"role": "user", "content": f"Manual:\n{context}\n\nQuestion: {question}"},
])
print("SAFETY FIRST:", safety)
print()
print(reply.message.content)

print("\nRetrieved from machine_manual.md:")
for h in hits:
    print("-", h.payload["text"].splitlines()[0])