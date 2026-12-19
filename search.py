import json, re, os
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from index import vector_search, client

CHUNKS = [json.loads(l) for l in Path("data/chunks.jsonl").open()]
BY_ID = {c["chunk_id"]: c for c in CHUNKS}


def tokenize(text: str):
    return re.findall(r"[a-z0-9.()]+", text.lower())   # keeps terms like 640.69(f)

bm25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS])
#RERANKER = os.getenv("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER = os.getenv("RERANKER", "BAAI/bge-reranker-base")
reranker = CrossEncoder(RERANKER)

def keyword_search(query: str, k: int = 20):
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(CHUNKS)), key=lambda i: scores[i], reverse=True)[:k]
    return [CHUNKS[i] for i in top]

def hybrid_search(query: str, k: int = 20, rrf_k: int = 60):
    # Reciprocal Rank Fusion: score = sum of 1/(rrf_k + rank) across both lists
    fused = {}
    for rank, c in enumerate(keyword_search(query, k)):
        fused[c["chunk_id"]] = fused.get(c["chunk_id"], 0) + 1 / (rrf_k + rank + 1)
    for rank, (_, c) in enumerate(vector_search(query, k)):
        fused[c["chunk_id"]] = fused.get(c["chunk_id"], 0) + 1 / (rrf_k + rank + 1)
    ranked = sorted(fused, key=fused.get, reverse=True)
    return [BY_ID[cid] for cid in ranked[:k]]

def rerank(query: str, candidates, top_n: int = 5):
    # Cross-encoder reads query + chunk TOGETHER, so it judges relevance more precisely
    scores = reranker.predict([(query, c["text"]) for c in candidates])
    order = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [(float(s), c) for s, c in order[:top_n]]

def search(query: str, top_n: int = 5):
    return rerank(query, hybrid_search(query), top_n)

if __name__ == "__main__":
    q = "When can a blood establishment release Source Plasma from quarantine hold?"
    for label, results in [
        ("VECTOR", [(s, c) for s, c in vector_search(q, 5)]),
        ("HYBRID + RERANK", search(q)),
    ]:
        print(f"\n=== {label} ===")
        for s, c in results:
            print(f"{s:7.3f} | {c['doc'][:40]} | p{c['page']} | {c['text'][:90]}")
    client.close()
