"""Step 4 eval: calibrate the abstain threshold on the reranker's top score.

answer.py refuses ("I couldn't find this...") when the best rerank score is below a
threshold, without calling the LLM. This eval measures, for every candidate threshold:
  - answer rate:  % of ANSWERABLE questions (eval/golden.jsonl) scoring >= threshold
  - refusal rate: % of UNANSWERABLE questions (eval/unanswerable.jsonl) scoring < threshold
and suggests a threshold. It also checks whether low-scoring answerable questions were
retrieved correctly at all (if not, refusing them is the right outcome).

Tools: your search.py pipeline (rank_bm25 + bge-small/Qdrant + RRF + the reranker set
by RERANKER, default BAAI/bge-reranker-base via sentence-transformers CrossEncoder),
json, statistics.

Run:  python eval_abstain.py
"""
import json
import os
import statistics
from pathlib import Path

from search import RERANKER, client, search

CURRENT = float(os.getenv("ABSTAIN_BELOW", "0.0"))   # the threshold answer.py uses today


def load(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def top_score(q):
    results = search(q, top_n=5)
    return (results[0][0], results[0][1]) if results else (float("-inf"), None)


def correct(g, chunk):
    pages = {g["page"], *g.get("alt_pages", [])}
    return chunk is not None and chunk["doc"] == g["doc"] and chunk["page"] in pages


def describe(name, scores):
    s = sorted(scores)
    print(f"  {name:13} n={len(s):2}  min {s[0]:7.3f} | p10 {s[len(s) // 10]:7.3f} | "
          f"median {statistics.median(s):7.3f} | max {s[-1]:7.3f}")


def main():
    gold, unans = load("eval/golden.jsonl"), load("eval/unanswerable.jsonl")
    if not gold or not unans:
        raise SystemExit("eval/golden.jsonl or eval/unanswerable.jsonl is empty")
    ans = []
    for g in gold:
        score, chunk = top_score(g["q"])
        ans.append({"q": g["q"], "score": score, "top1_correct": correct(g, chunk)})
    una = []
    for u in unans:
        score, chunk = top_score(u["q"])
        una.append({"q": u["q"], "type": u["type"], "score": score,
                    "top": f'{chunk["doc"][:35]} p{chunk["page"]}' if chunk else "-"})

    print(f"== Top rerank score distributions (reranker: {RERANKER}) ==")
    describe("answerable", [a["score"] for a in ans])
    for t in ("off-topic", "not-covered", "near-miss"):
        group = [u["score"] for u in una if u["type"] == t]
        if group:
            describe(t, group)

    def rates(th):
        answered = sum(a["score"] >= th for a in ans) / len(ans)
        refused = sum(u["score"] < th for u in una) / len(una)
        return answered, refused

    print("\n== Threshold sweep ==")
    print(f"  {'threshold':>10} {'answer rate':>12} {'refusal rate':>13} {'balanced':>9}")
    candidates = sorted({round(x["score"], 3) for x in ans + una})
    best = max(candidates, key=lambda th: (sum(rates(th)), -th))
    step = max(1, len(candidates) // 15)
    for th in sorted(set(candidates[::step] + [best, CURRENT])):
        a, r = rates(th)
        tag = "  <- best balance" if th == best else ("  <- current" if th == CURRENT else "")
        print(f"  {th:10.3f} {a:12.2f} {r:13.2f} {(a + r) / 2:9.2f}{tag}")
    a, r = rates(CURRENT)
    print(f"\n  current threshold {CURRENT}: answers {a:.0%} of answerable, refuses {r:.0%} of unanswerable")

    print("\n== Lowest-scoring answerable questions (refused first as the threshold rises) ==")
    for a in sorted(ans, key=lambda x: x["score"])[:6]:
        print(f"  {a['score']:7.3f}  top-1 {'correct' if a['top1_correct'] else 'WRONG  '}  {a['q'][:70]}")

    print("\n== Unanswerable questions, highest score first (hardest to refuse) ==")
    for u in sorted(una, key=lambda x: -x["score"]):
        print(f"  {u['score']:7.3f}  [{u['type']:11}] {u['q'][:55]}  -> {u['top']}")


if __name__ == "__main__":
    main()
    client.close()