# RegWatch RAG

Question answering over FDA regulatory guidance documents, with cited answers (document + page).
Runs **fully offline**: local embeddings, local reranker, local LLM via Ollama. No API keys needed.

## Architecture

| File | What it does |
|---|---|
| `ingest.py` | Extracts text per page; stores a SHA-256 hash per document |
| `chunk.py` | Cleans text (page headers, ToC dot leaders), chunks with overlap, keeps page metadata |
| `index.py` | Embeds chunks and indexes them in Qdrant (embedded mode) |
| `search.py` | BM25 + dense search, Reciprocal Rank Fusion, cross-encoder reranking |
| `answer.py` | Grounded answer generation with numbered citations |
| `api.py` | FastAPI service (`POST /ask`, `GET /health`) |
| `eval.py` | Retrieval evaluation (recall@5, MRR) on a golden question set |
| `pick.py` | Samples random chunks to help write golden questions |

## Design choices

- **Page-level chunking** so every answer can cite an exact page.
- **Hybrid search**: regulatory text relies on exact terms (e.g. "21 CFR 640.69(f)") that dense embeddings blur. BM25 catches them, and RRF merges both rankings by rank, so their incompatible score scales don't matter.
- **Rerank only the top 20**: a cross-encoder reads query and chunk together, so it's more accurate but slower; it runs on candidates, not the whole index.
- **Document hashes in chunk IDs** (`<hash>-p<page>-c<n>`): when a PDF changes, its hash changes, so only that document's chunks need re-indexing.
- **Offline stack**: suits on-premises / air-gapped deployments. The LLM is a config switch (Ollama ↔ hosted API).
- **Temperature 0** for factual, repeatable answers.

## Results

Corpus: FDA guidance PDFs (blood products, clinical trial GCP, dietary supplements, food safety), 1,156 chunks.

**Retrieval eval** (10 golden questions written from randomly sampled chunks, each labelled with the correct document + page; drafted with AI assistance, reviewed by me):

| Method | Recall@5 | MRR |
|---|---|---|
| Vector only | 1.00 | 0.67 |
| Hybrid + rerank | 1.00 | **0.95** |

Both methods retrieve the right page within the top 5; hybrid + rerank ranks it **first** far more often (MRR 0.67 → 0.95), which matters because the LLM leans most on the top sources.

**Example: "When can a blood establishment release Source Plasma from quarantine hold?"**

| | Vector only | Hybrid + rerank |
|---|---|---|
| Rank 1 | Wrong document (HBV quarantine guidance) | Correct document (2022-617, p5) |
| Correct document in top 5 | 3 / 5 | 4 / 5 |

## Known limitations (found during testing)

- **Citation faithfulness with a small local model.** With `qwen2.5:3b`, retrieval returned the right passage (a 60-day minimum quarantine hold, 2022-617 p9), but the model answered with details from a different document (HBV guidance) and cited the wrong source. A stricter grounding prompt didn't fix it. With a clearer query, the correct passage ranked #1 and the answer was correct, but the model duplicated the sentence and also cited an unrelated document. Mitigations: a larger model, and an automated check that verifies each cited claim against its chunk.
- **Chunk boundaries** can split a requirement across chunks (the 60-day rule's exception continues in the next chunk).
- **Cover pages** with enough text still get indexed; boilerplate filtering needs improvement.
- **Small eval set**: 10 questions derived from known chunks are easier than real user queries.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b          # install Ollama from ollama.com first
# put PDFs in data/raw/
python ingest.py && python chunk.py && python index.py
python answer.py                 # example question
python -m uvicorn api:app --reload   # then open http://127.0.0.1:8000/docs
python eval.py                   # retrieval metrics
```

## Next steps

- Faithfulness evaluation (RAGAS or claim-by-claim checks) and running evals in CI
- Larger golden set, including questions the documents can't answer
- Incremental re-indexing: re-embed only documents whose hash changed
- Section-aware chunking based on document headings
- Expose search as an MCP tool for AI agents
- Metadata filters and document-level access control

## Note on tooling

Built with an AI coding assistant (Claude) for guidance and code review. All code was run, tested and checked by me.

## Unanswerable questions

Tested 6 questions the documents can't answer (off-topic, regulatory-but-uncovered, and near-misses):

| Question type | Top rerank score | Result |
|---|---|---|
| Off-topic (e.g. "capital of France") | -10.5, -9.0 | Refused |
| Regulatory but not covered (crypto policy, EMA device software) | -4.7, -0.6 | Refused |
| Near miss: cadmium limit for adult rice (docs cover baby food only) | -2.4 | Refused |
| Near miss: Source Plasma storage *after* release | +8.3 | Answered a different question (quarantine *before* release) |

All answerable test questions scored 4-10 and all unanswerable ones scored below 0, so `answer.py` now **abstains before calling the LLM** when the top rerank score is below 0.
The near-miss failure can't be caught by a score threshold (the topic matches); it needs a faithfulness check that the answer addresses the actual question. Planned next step.
