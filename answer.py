import json
import ollama
from search import search, client

MODEL = "qwen2.5:3b"   # local model via Ollama: no API key, works offline

SYSTEM = """You answer questions about FDA/EMA regulatory guidance.
Rules:
1. Use ONLY the numbered sources. Every sentence must be directly supported by the source you cite.
2. Cite like [1] after each sentence. Never cite a source for information it does not contain.
3. Do not combine facts from different documents unless the question asks for it.
4. If the sources don't answer the question, say: "I couldn't find this in the indexed documents."
Keep the answer short and quote key requirements exactly."""


def answer(question: str):
    results = search(question, top_n=5)
    sources = "\n\n".join(
        f"[{i}] ({c['doc']}, page {c['page']})\n{c['text']}"
        for i, (_, c) in enumerate(results, start=1)
    )
    resp = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0},   # deterministic answers, fewer hallucinations
    )
    return {
        "answer": resp["message"]["content"],
        "sources": [
            {"n": i, "doc": c["doc"], "page": c["page"], "score": round(s, 3)}
            for i, (s, c) in enumerate(results, start=1)
        ],
    }


if __name__ == "__main__":
    q = "When can a blood establishment release Source Plasma from quarantine hold?"
    print(json.dumps(answer(q), indent=2))
    client.close()
