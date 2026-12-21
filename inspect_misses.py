import json
from search import hybrid_search, rerank, client

QUESTIONS = [
    "Do Source Plasma donations have to be tested for HTLV?",
    "Can a certificate of analysis be submitted instead of full specifications for the active ingredient in an OTC monograph order request?",
    "Does FDA approve new dietary ingredient notifications?",
]
gold = {g["q"]: g for g in (json.loads(l) for l in open("eval/golden.jsonl") if l.strip())}
for q in QUESTIONS:
    g = gold[q]
    ranked = rerank(q, hybrid_search(q, 20), top_n=20)
    print("=" * 100)
    print("Q:", q)
    print("gold:", g["doc"][:60], "p", g["page"])
    for i, (score, c) in enumerate(ranked, start=1):
        is_gold = c["doc"] == g["doc"] and c["page"] == g["page"]
        if i <= 5 or is_gold:
            mark = "  <== GOLD" if is_gold else ""
            print(f"{i:2}. {score:6.2f} | {c['doc'][:45]} p{c['page']}{mark}")
            print("      ", c["text"][:220].replace("\n", " "))
client.close()