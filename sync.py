"""Incremental re-indexing.

Only new or changed PDFs are re-chunked and re-embedded. Deleted PDFs are removed.
How it knows: data/manifest.json stores the SHA-256 hash of every PDF from the last sync.
If a file's bytes change, its hash changes, so only that document is re-processed.

Run:  python sync.py
"""
import json
import uuid
from pathlib import Path

import fitz  # PyMuPDF
from qdrant_client.models import (Distance, FieldCondition, Filter, MatchValue,
                                  PointStruct, VectorParams)

from chunk import page_chunks
from index import COLLECTION, client, model
from ingest import RAW, file_hash

MANIFEST = Path("data/manifest.json")   # {pdf name: sha256} from the last successful sync
CHUNKS = Path("data/chunks.jsonl")      # BM25 in search.py is built from this file


def chunks_for(pdf: Path, h: str):
    """Extract one PDF and chunk it with the SAME rules as chunk.py (page_chunks)."""
    out = []
    for page_no, page in enumerate(fitz.open(pdf), start=1):
        raw = page.get_text().strip()
        if not raw:
            continue
        for i, text in enumerate(page_chunks(raw)):
            out.append({
                "chunk_id": f"{h[:12]}-p{page_no}-c{i}",
                "doc": pdf.name,
                "doc_hash": h,
                "page": page_no,
                "text": text,
            })
    return out


def point_id(doc: str, chunk_id: str) -> str:
    # Stable ID: the same chunk always gets the same Qdrant point ID
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc}/{chunk_id}"))


def delete_doc(name: str):
    # Remove every point whose payload "doc" equals this file name
    client.delete(COLLECTION, points_selector=Filter(
        must=[FieldCondition(key="doc", match=MatchValue(value=name))]))


def sync():
    first_run = not MANIFEST.exists()
    old = {} if first_run else json.loads(MANIFEST.read_text())
    current = {p.name: (p, file_hash(p)) for p in sorted(RAW.glob("*.pdf"))}

    if first_run and client.collection_exists(COLLECTION):
        # Old index.py used integer IDs; start clean once so all points use stable IDs
        client.delete_collection(COLLECTION)
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config=VectorParams(
            size=model.get_sentence_embedding_dimension(), distance=Distance.COSINE))

    new = [n for n in current if n not in old]
    changed = [n for n in current if n in old and old[n] != current[n][1]]
    deleted = [n for n in old if n not in current]
    print(f"new {len(new)} | changed {len(changed)} | deleted {len(deleted)} | "
          f"unchanged {len(current) - len(new) - len(changed)}")

    # 1. Drop old chunks of changed/deleted docs (from Qdrant and from the BM25 file)
    stale = set(changed) | set(deleted)
    kept = [] if first_run or not CHUNKS.exists() else [
        c for c in map(json.loads, CHUNKS.open()) if c["doc"] not in stale]
    for name in stale:
        delete_doc(name)

    # 2. Chunk + embed + upsert only new/changed docs
    added = []
    for name in new + changed:
        pdf, h = current[name]
        chunks = chunks_for(pdf, h)
        if chunks:
            vectors = model.encode([c["text"] for c in chunks], batch_size=32,
                                   normalize_embeddings=True)
            client.upsert(COLLECTION, points=[
                PointStruct(id=point_id(c["doc"], c["chunk_id"]), vector=v.tolist(), payload=c)
                for c, v in zip(chunks, vectors)])
        added += chunks
        print(f"  re-indexed {name}: {len(chunks)} chunks")

    # 3. Rewrite chunks.jsonl for BM25, then save the manifest (only after success)
    tmp = CHUNKS.with_suffix(".tmp")
    with tmp.open("w") as f:
        for c in kept + added:
            f.write(json.dumps(c) + "\n")
    tmp.replace(CHUNKS)
    MANIFEST.write_text(json.dumps({n: h for n, (_, h) in current.items()}, indent=2))
    print(f"total chunks: {len(kept) + len(added)}  (re-embedded {len(added)})")


if __name__ == "__main__":
    sync()
    client.close()