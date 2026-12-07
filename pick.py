import json, random
random.seed(7)
chunks = [json.loads(l) for l in open("data/chunks.jsonl")]
for c in random.sample(chunks, 10):
    print(f'\nDOC: {c["doc"]}\nPAGE: {c["page"]}\n{c["text"][:500]}\n' + "-"*60)
