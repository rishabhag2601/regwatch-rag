"""Eval for the INGESTION step (ingest.py -> data/pages.jsonl). No LLM, no labels.

Tools: PyMuPDF (fitz) to re-read the PDFs, hashlib (SHA-256) to detect stale data,
json/pathlib to read records, collections/statistics/string/time for the checks.

Run:  python ingest.py && python eval_ingestion.py
"""
import hashlib
import json
import statistics
import string
import time
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

RAW = Path("data/raw")
PAGES = Path("data/pages.jsonl")
THIN_WORDS = 40          # same cut-off chunk.py uses (MIN_WORDS)
OK_CHARS = set(string.ascii_letters + string.digits + string.punctuation + " \n\t\u2013\u2014\u2018\u2019\u201c\u201d\u00a7\u00b0\u2022")


def tag(ok):
    return "PASS" if ok else "WARN"


def odd_ratio(text):
    return sum(ch not in OK_CHARS for ch in text) / max(len(text), 1)


def main():
    records = [json.loads(line) for line in PAGES.open()]
    pdfs = {p.name: p for p in sorted(RAW.glob("*.pdf"))}

    # 1. Coverage: pages with text vs total pages (re-read with PyMuPDF)
    print("== 1. Coverage: pages with text / total pages ==")
    total = with_text = 0
    seconds = 0.0
    for name, path in pdfs.items():
        start = time.perf_counter()
        doc = fitz.open(path)
        n_text = sum(bool(page.get_text().strip()) for page in doc)
        seconds += time.perf_counter() - start
        total += len(doc)
        with_text += n_text
        flag = "   <-- under 80%: scanned? needs OCR" if n_text < 0.8 * len(doc) else ""
        print(f"  {name[:55]:55} {n_text:4}/{len(doc):<4}{flag}")
    print(f"  TOTAL {with_text}/{total} ({100 * with_text / max(total, 1):.1f}%)  [{tag(with_text >= 0.95 * total)}]")
    print(f"  speed: {1000 * seconds / max(total, 1):.1f} ms per page")

    # 2. Records match the folder (no missing or leftover documents)
    print("\n== 2. pages.jsonl matches the PDFs in data/raw ==")
    per_doc = Counter(r["doc"] for r in records)
    missing = [n for n in pdfs if n not in per_doc]
    leftover = [n for n in per_doc if n not in pdfs]
    print(f"  PDFs with no records: {len(missing)}  [{tag(not missing)}]  {missing[:5]}")
    print(f"  records for PDFs no longer in folder: {len(leftover)}  [{tag(not leftover)}]  {leftover[:5]}")
    mismatch = [n for n in pdfs if n in per_doc and per_doc[n] != sum(
        bool(p.get_text().strip()) for p in fitz.open(pdfs[n]))]
    print(f"  PDFs whose record count != pages with text: {len(mismatch)}  [{tag(not mismatch)}]  {mismatch[:5]}")

    # 3. Stale data: stored hash vs current file hash (hashlib SHA-256)
    print("\n== 3. Freshness: stored doc_hash vs current file ==")
    stored = {r["doc"]: r["doc_hash"] for r in records}
    stale = [n for n, p in pdfs.items()
             if n in stored and stored[n] != hashlib.sha256(p.read_bytes()).hexdigest()]
    print(f"  stale documents (PDF changed, not re-ingested): {len(stale)}  [{tag(not stale)}]  {stale[:5]}")

    # 4. Record integrity (citations depend on doc + page)
    print("\n== 4. Record integrity ==")
    broken = sum(not all(r.get(k) for k in ("doc", "doc_hash", "page", "text")) for r in records)
    dup = sum(n - 1 for n in Counter((r["doc"], r["page"]) for r in records).values() if n > 1)
    out_of_range = sum(1 for r in records if r["doc"] in pdfs
                       and not 1 <= r["page"] <= len(fitz.open(pdfs[r["doc"]])))
    print(f"  missing fields: {broken} [{tag(broken == 0)}] | duplicate (doc, page): {dup} [{tag(dup == 0)}]"
          f" | page out of range: {out_of_range} [{tag(out_of_range == 0)}]")

    # 5. Text quality
    print("\n== 5. Text quality ==")
    words = [len(r["text"].split()) for r in records]
    print(f"  words per page: min {min(words)} | median {statistics.median(words):.0f} | max {max(words)}")
    thin = [r for r in records if len(r["text"].split()) < THIN_WORDS]
    print(f"  thin pages (<{THIN_WORDS} words, e.g. covers or forms): {len(thin)}")
    for r in thin[:5]:
        print(f"    - {r['doc'][:40]} p{r['page']}: {r['text'][:60]!r}")
    garbled = [r for r in records if odd_ratio(r["text"]) > 0.05]
    print(f"  garbled pages (>5% unusual characters): {len(garbled)}  [{tag(not garbled)}]")
    for r in garbled[:3]:
        print(f"    - {r['doc'][:40]} p{r['page']}: {r['text'][:60]!r}")


if __name__ == "__main__":
    main()