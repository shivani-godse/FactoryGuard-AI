from pathlib import Path
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
text = (ROOT / "manuals" / "machine_manual.md").read_text(encoding="utf-8")
chunks = [c.strip() for c in text.split("\n## ")[1:]]

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = QdrantClient(path=str(ROOT / "qdrant_data"))

if client.collection_exists("manuals"):
    client.delete_collection("manuals")
client.create_collection("manuals", vectors_config=models.VectorParams(
    size=384, distance=models.Distance.COSINE))

vectors = embedder.encode(chunks, normalize_embeddings=True)
client.upsert("manuals", points=[
    models.PointStruct(id=i, vector=v.tolist(), payload={"text": c})
    for i, (c, v) in enumerate(zip(chunks, vectors))])

question = "Torque is high and speed is dropping. What should I check?"
hits = client.query_points(
    "manuals", query=embedder.encode(question, normalize_embeddings=True).tolist(),
    limit=2).points

for hit in hits:
    print(f"\nScore {hit.score:.3f} | Source: machine_manual.md\n{hit.payload['text']}")
client.close()