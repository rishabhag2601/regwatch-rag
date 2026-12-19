import json, random, re
from pathlib import Path

random.seed(42)
chunks = [json.loads(l) for l in open("data/chunks.jsonl")]
picked = {}

by_doc = {}
for c in chunks:
    if len(c["text"].split()) >= 150:
        by_doc.setdefault(c["doc"], []).append(c)
for doc, cs in by_doc.items():
    c = random.choice(cs)
    picked[c["chunk_id"]] = ("per-doc", c)

rescued = {("64700835fnl_OTC", 14), ("64700835fnl_OTC", 19), ("64700835fnl_OTC", 20),
           ("64700835fnl_OTC", 23), ("53910876fnl", 73)}
for c in chunks:
    if (c["doc"][:16], c["page"]) in rescued or (c["doc"][:11], c["page"]) in rescued:
        picked.setdefault(c["chunk_id"], ("rescued-page", c))

code = re.compile(r"\b\d{2,3}\s*CFR\s*\d+|\b\d{3}\.\d+\([a-z]\)")
coded = [c for c in chunks if code.search(c["text"]) and c["chunk_id"] not in picked]
for c in random.sample(coded, min(6, len(coded))):
    picked[c["chunk_id"]] = ("exact-code", c)

Path("eval").mkdir(exist_ok=True)
with open("eval/golden_candidates.jsonl", "w") as f:
    for cid, (why, c) in picked.items():
        f.write(json.dumps({"why": why, "chunk_id": cid, "doc": c["doc"],
                            "page": c["page"], "text": c["text"]}) + "\n")
print(len(picked), "chunks written to eval/golden_candidates.jsonl")