"""Retrieval ablation eval: BM25 vs vector vs hybrid (RRF) vs hybrid + rerank.

A hit = the labelled (doc, page) from eval/golden.jsonl, or one of its "alt_pages",
appears in the results.
Metrics per method: recall@1, recall@5, recall@20, MRR (within top 20), latency.
Also broken down by question type, plus a list of misses to inspect.

Tools: rank_bm25 (keyword_search), sentence-transformers + qdrant-client (vector_search),
plain Python RRF (hybrid_search), sentence-transformers CrossEncoder (rerank),
time.perf_counter for latency, statistics for averages.

Run:  python eval_retrieval.py
"""
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from search import client, hybrid_search, keyword_search, rerank, vector_search

GOLD = [json.loads(line) for line in Path("eval/golden.jsonl").open() if line.strip()]
K = 20

METHODS = {
    "bm25 only":       lambda q: keyword_search(q, K),
    "vector only":     lambda q: [c for _, c in vector_search(q, K)],
    "hybrid (rrf)":    lambda q: hybrid_search(q, K),
    "hybrid + rerank": lambda q: [c for _, c in rerank(q, hybrid_search(q, K), top_n=K)],
}


def correct_pages(g):
    """The labelled page plus any alternative pages that also answer the question.
    Golden lines may add  "alt_pages": [9, 12]  (same document)."""
    return {(g["doc"], p) for p in [g["page"], *g.get("alt_pages", [])]}


def rank_of(results, g):
    ok = correct_pages(g)
    for r, c in enumerate(results, start=1):
        if (c["doc"], c["page"]) in ok:
            return r
    return None


def summarise(ranks):
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r and r <= k) / n
    mrr = sum(1 / r for r in ranks if r) / n
    return hit(1), hit(5), hit(20), mrr


def main():
    ranks = defaultdict(list)                 # method -> rank per question (None = miss)
    times = defaultdict(list)                 # method -> seconds per question
    by_type = defaultdict(lambda: defaultdict(list))
    for g in GOLD:
        qtype = g.get("type", "original")
        for name, run in METHODS.items():
            start = time.perf_counter()
            results = run(g["q"])
            times[name].append(time.perf_counter() - start)
            r = rank_of(results, g)
            ranks[name].append(r)
            by_type[qtype][name].append(r)

    print(f"== Retrieval ablation ({len(GOLD)} questions, page-level hits, top {K}) ==")
    print(f"  {'method':16} {'R@1':>5} {'R@5':>5} {'R@20':>5} {'MRR':>5}   {'avg ms':>7} {'p95 ms':>7}")
    for name in METHODS:
        r1, r5, r20, mrr = summarise(ranks[name])
        t = sorted(times[name])
        p95 = t[min(len(t) - 1, int(0.95 * len(t)))]
        print(f"  {name:16} {r1:5.2f} {r5:5.2f} {r20:5.2f} {mrr:5.2f}   "
              f"{1000 * statistics.mean(t):7.0f} {1000 * p95:7.0f}")
    print("  (first question includes model warm-up; rerank latency includes the hybrid search)")

    print("\n== recall@5 by question type ==")
    print(f"  {'type':14} {'n':>3}  " + "  ".join(f"{m[:12]:>12}" for m in METHODS))
    for qtype, per_method in by_type.items():
        n = len(next(iter(per_method.values())))
        row = "  ".join(f"{summarise(per_method[m])[1]:12.2f}" for m in METHODS)
        print(f"  {qtype:14} {n:3}  {row}")

    print("\n== Misses: correct page not in top 5 ==")
    for name in METHODS:
        misses = [(g, r) for g, r in zip(GOLD, ranks[name]) if not r or r > 5]
        print(f"  {name} ({len(misses)}):")
        for g, r in misses:
            where = f"rank {r}" if r else f"not in top {K}"
            print(f"    - [{g.get('type', 'original')}] {g['q'][:70]}  -> {where}")


if __name__ == "__main__":
    main()
    client.close()