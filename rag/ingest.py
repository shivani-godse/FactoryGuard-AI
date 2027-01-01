from pathlib import Path
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
chunks = [{"text": part.strip(), "source": path.name}
          for path in sorted((ROOT / "manuals").glob("*.md"))
          for part in path.read_text(encoding="utf-8").split("\n## ")[1:]]

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)

client = QdrantClient(path=str(ROOT / "qdrant_data"))
if client.collection_exists("manuals"):
    client.delete_collection("manuals")
client.create_collection("manuals", vectors_config=models.VectorParams(
    size=384, distance=models.Distance.COSINE))
client.upsert("manuals", points=[
    models.PointStruct(id=i, vector=v.tolist(), payload=c)
    for i, (c, v) in enumerate(zip(chunks, vectors))])
client.close()
print("Indexed sections:", len(chunks))