from answer import answer
from search import client

QUESTIONS = [
    # completely off-topic
    "What is the capital of France?",
    "How do I reset my iPhone?",
    # regulatory-sounding but not in these PDFs
    "What is the FDA's policy on cryptocurrency payments by drug companies?",
    "What are EMA requirements for medical device software in Europe?",
    # close to the documents but not answered by them (the hardest kind)
    "What cadmium limit applies to rice sold for adults?",
    "How long can Source Plasma be stored after it is released from quarantine?",
]

for q in QUESTIONS:
    r = answer(q)
    top = r["sources"][0]
    print("=" * 80)
    print("Q:", q)
    print(f"Top source: {top['doc'][:50]} p{top['page']}  rerank score={top['score']}")
    print("A:", r["answer"])

client.close()
