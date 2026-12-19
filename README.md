# RegWatch RAG

Question answering over FDA regulatory guidance documents, with cited answers (document + page).
Runs **fully offline**: local embeddings, local reranker, local LLM via Ollama. No API keys needed.

Every stage of the pipeline is evaluated, from PDF parsing to the final answer. The full record of what was measured, which bugs were found and how they were fixed is in [docs/ENGINEERING_LOG.pdf](docs/ENGINEERING_LOG.pdf).

## Headline results

Corpus: 22 FDA guidance PDFs, 628 pages, 1,154 chunks. Golden set: 43 answerable questions (each labelled with the correct document and page) plus 20 unanswerable ones.

| Stage | Metric | Result |
|---|---|---|
| Ingestion | Pages with extractable text | 627 / 628 (99.8%) |
| Chunking | Boilerplate leakage (repeated headers in chunks) | 14% → **0%** |
| Retrieval | Recall@5 / MRR (hybrid + bge-reranker-base) | **0.95 / 0.81** |
| Abstain | Answerable answered / unanswerable refused before the LLM | 98% / 70% (threshold 0.37) |
| Generation | Unanswerable questions refused overall (threshold + LLM) | **20 / 20, 0 hallucinated** |
| Generation | Answered questions citing the correct page | 86% |
| Latency | Mean time per answered question (MacBook Air, CPU) | 6.8 s |

## Architecture

```
PDFs -> ingest.py -> chunk.py -> sync.py / index.py -> Qdrant (dense) + BM25 corpus
                                                              |
question -> search.py: BM25 top 20 + vector top 20 -> RRF -> cross-encoder rerank -> top 5
                                                              |
              answer.py: refuse if top score < 0.37, else grounded answer with [n] citations
                                                              |
                                                     api.py (FastAPI)
```

| File | What it does | Main tools |
|---|---|---|
| `ingest.py` | Extracts text per page; stores a SHA-256 hash per document | PyMuPDF, hashlib |
| `chunk.py` | Removes headers, margin line numbers, page numbers and ToC pages; 250-word chunks with 50 overlap, split further above 500 tokens; keeps page metadata | re, transformers tokenizer |
| `index.py` | Full build: embeds chunks into Qdrant (embedded mode) | sentence-transformers (BAAI/bge-small-en-v1.5), qdrant-client |
| `sync.py` | Incremental build: only new or changed PDFs are re-chunked and re-embedded; deleted PDFs are removed | hashlib, qdrant-client |
| `search.py` | BM25 + dense search, Reciprocal Rank Fusion, cross-encoder reranking | rank_bm25, qdrant-client, sentence-transformers CrossEncoder (BAAI/bge-reranker-base) |
| `answer.py` | Abstain check, then a grounded answer with numbered citations | Ollama (qwen2.5:7b) |
| `api.py` | FastAPI service (`POST /ask`, `GET /health`) | FastAPI, Pydantic, uvicorn |

## Design choices

- **Page-level chunks** so every answer can cite an exact page.
- **Hybrid search**: regulatory text relies on exact terms (e.g. "21 CFR 640.69(f)") that dense embeddings blur. On exact-code questions BM25 reached recall@5 0.83 and vectors 0.33. RRF merges both rankings by rank, so their incompatible score scales don't matter.
- **Rerank only the top 20** with a cross-encoder, which reads question and chunk together: more accurate, but too slow for the whole index.
- **Two safety layers against unanswerable questions**: a rerank-score threshold refuses off-topic questions before the LLM is called; for near-misses that score high (same topic, different question), the prompt tells the model to say it couldn't find the answer.
- **Incremental re-indexing** (`sync.py`): `data/manifest.json` stores each PDF's SHA-256 hash; unchanged PDFs are skipped and Qdrant point IDs are stable (UUID5 of doc + chunk ID). A change to the chunking *code* needs a full rebuild (delete the manifest), because hashes only detect changed documents.
- **One source of chunking rules**: `page_chunks()` in `chunk.py` is used by both the full build and `sync.py`.
- **Token-aware chunk limit**: any chunk over 500 bge tokens is split, because text past the 512-token limit is silently truncated when embedded.
- **Offline stack** for on-premises or air-gapped use. Models are config switches: `MODEL` in `answer.py`, `RERANKER` and `ABSTAIN_BELOW` environment variables.
- **Temperature 0** for factual, repeatable answers.

## Evaluation

All evals are scripts in the repo; results are saved in `eval/results/`.

### 1. Ingestion (`eval_ingestion.py`), no LLM or labels

Parse coverage, consistency with the source folder, hash-based freshness, record integrity and text quality. 627 / 628 pages have text; no stale or broken records.

### 2. Chunking (`eval_chunking.py`), no LLM or labels

| Check | Before | After |
|---|---|---|
| "Draft – Not for Implementation" header in chunks (3 dash spellings, found by counting repeated lines) | 167 chunks | 0 |
| Chunks over bge's 512-token limit (silently truncated) | 4 (max 631 tokens) | 0 (max 487) |
| Real content pages dropped by the old table-of-contents filter | 4 pages | 0 |
| Chunks with margin line numbers from draft guidances | 159 | 10 flagged: 7 are footnote numbers (false alarms), 3 table leftovers accepted |
| Symbol-font glyphs | 2 | 0 |
| Chunks ending mid-sentence | 68% | 64% |

### 3. Retrieval (`eval_retrieval.py`), ablation on 43 questions

| Method | R@1 | R@5 | R@20 | MRR | Avg latency |
|---|---|---|---|---|---|
| BM25 only | 0.47 | 0.88 | 1.00 | 0.63 | 2 ms |
| Vector only | 0.53 | 0.84 | 0.91 | 0.67 | 9 ms |
| Hybrid (RRF) | 0.53 | 0.91 | 1.00 | 0.69 | 8 ms |
| Hybrid + bge-reranker-base | **0.70** | **0.95** | 1.00 | **0.81** | 680 ms |

- The golden set grew from 10 to 43 questions (one per PDF, rescued pages, exact-code questions). MRR on the original 10 was 0.95; 0.81 on 43 is the more honest number.
- The first reranker, ms-marco-MiniLM-L-6-v2, confused HTLV with HBV (similar acronyms). bge-reranker-base fixed that and reached R@5 0.95 vs 0.91, at about 6× the latency.
- Questions can list alternative correct pages (`alt_pages`), because some facts appear on several pages.

### 4. Abstain threshold (`eval_abstain.py`)

bge-reranker-base scores from 0 to 1, so the old threshold of 0 (tuned for MiniLM's raw scores) refused nothing. A sweep over 43 answerable and 20 unanswerable questions set it to **0.37**: 98% of answerable questions answered, 70% of unanswerable refused before the LLM. Off-topic questions score about 0; near-misses score up to 0.98, so a threshold alone can't catch them.

### 5. Generation (`eval_generation.py`, `label_judge.py`), local LLM judge

qwen2.5:7b generates; llama3.1:8b (a bigger model from a different family, to reduce self-preference bias) judges faithfulness, citation accuracy and correctness.

| Metric | Result |
|---|---|
| Unanswerable refused | 20 / 20 (14 by threshold, 6 by the LLM), 0 hallucinated |
| Answerable answered | 86% (37 / 43) |
| Answered questions citing a source / all [n] valid | 100% / 100% |
| Answered questions citing the gold page | 86% |
| Citation format as instructed (`[n]` only) | 78% |
| Judge correctness (28 with reference answers) | 27 correct, 1 partial, 0 wrong |

Findings:
- **Over-refusal**: 4 answerable questions were refused even though the correct page was source [1]; the strict grounding rules make the model cautious with "no" answers and short facts.
- **Wrong-page citations** still occur: a correct answer about the active ingredient cited the drug-product page.
- **The judge is too lenient** (100% faithful, 100% citation accuracy) while missing off-target answers and a wrong citation. `label_judge.py` measures agreement with human labels and Cohen's kappa; calibration is in progress.
- An early report understated citations because the eval's parser didn't read `[1, page 8]`. That was an eval bug, now fixed.

## Known limitations

- **Over-refusal** on about 9% of answerable questions (see above).
- **Needle-in-a-chunk**: when one decisive sentence sits inside a chunk about something broader ("FDA does not approve NDI notifications"), retrieval can miss it. Smaller chunks or parent-child retrieval would help.
- **Chunk boundaries** can split a requirement from its exception; section-aware chunking would help.
- **LLM judge not yet calibrated**; its scores are not trusted on their own.
- **Small eval sets** (43 + 20 questions): one question is worth about 0.02, so small differences are noise. Thresholds were calibrated on the same questions they are measured on.
- **CPU latency**: about 7 s per answer on a laptop.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b           # generator; install Ollama from ollama.com first
# put PDFs in data/raw/
python ingest.py && python chunk.py && python index.py   # full build
python sync.py                   # or incremental build (re-run after adding/changing PDFs)
python answer.py                 # example question
python -m uvicorn api:app --reload   # then open http://127.0.0.1:8000/docs
```

Evals:

```bash
python eval_ingestion.py && python eval_chunking.py   # data quality
python eval_retrieval.py                               # retrieval ablation
python eval_abstain.py                                 # abstain threshold sweep
ollama pull llama3.1:8b && python eval_generation.py   # generation + local judge (~45 min on a laptop)
python label_judge.py                                  # human labels vs judge (kappa)
```

Switches: `RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2` (faster reranker), `ABSTAIN_BELOW=0.37`, `JUDGE_MODEL=llama3.1:8b`.

## Next steps

- Finish judge calibration; make the judge check each claim and citation separately if agreement is low
- Reduce over-refusal by relaxing the prompt, measured against refusal on unanswerable questions
- Latency and cost per stage; one command that runs every eval
- Docker packaging (API, Ollama, Qdrant) for server deployment
- Section-aware or parent-child chunking
- Expose search as an MCP tool for AI agents

## Note on tooling

Built with an AI coding assistant (Claude) for guidance and code review. All code was run, tested and checked by me; the golden questions were drafted with AI assistance and reviewed by me.