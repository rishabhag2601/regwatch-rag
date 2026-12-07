import json
from pathlib import Path
from search import search, vector_search, client

GOLD = [json.loads(l) for l in Path("eval/golden.jsonl").open() if l.strip()]
K = 5

def rank_of(results, g):
    for r, c in enumerate(results, start=1):
        if c["doc"] == g["doc"] and c["page"] == g["page"]:
            return r
    return None

def evaluate(name, retrieve):
    hits, rr = 0, 0.0
    for g in GOLD:
        r = rank_of(retrieve(g["q"]), g)
        if r:
            hits += 1
            rr += 1 / r
    print(f"{name:18} recall@{K} = {hits/len(GOLD):.2f}   MRR = {rr/len(GOLD):.2f}   (n={len(GOLD)})")

evaluate("vector only",     lambda q: [c for _, c in vector_search(q, K)])
evaluate("hybrid + rerank", lambda q: [c for _, c in search(q, K)])
client.close()
