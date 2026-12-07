import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

CHUNKS = Path("data/chunks.jsonl")
COLLECTION = "regwatch"
MODEL_NAME = "BAAI/bge-small-en-v1.5"   # small, runs locally on CPU

model = SentenceTransformer(MODEL_NAME)
client = QdrantClient(path="data/qdrant")  # embedded Qdrant, no Docker needed


def build_index():
    chunks = [json.loads(l) for l in CHUNKS.open()]
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[PointStruct(id=i, vector=v.tolist(), payload=c)
                for i, (v, c) in enumerate(zip(vectors, chunks))],
    )
    print(f"Indexed {len(chunks)} chunks")


def vector_search(query: str, k: int = 5):
    # bge models expect this prefix on queries (not on documents)
    q = model.encode("Represent this sentence for searching relevant passages: " + query,
                     normalize_embeddings=True)
    hits = client.query_points(COLLECTION, query=q.tolist(), limit=k).points
    return [(h.score, h.payload) for h in hits]


if __name__ == "__main__":
    build_index()
    question = "When can a blood establishment release Source Plasma from quarantine hold?"
    for score, c in vector_search(question):
        print(f"{score:.3f} | {c['doc'][:45]} | p{c['page']} | {c['text'][:120]}")
    client.close()
