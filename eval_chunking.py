"""Eval for the CHUNKING step (chunk.py: pages.jsonl -> chunks.jsonl). No LLM, no labels.

Tools: your chunk.py functions (is_noise, clean, MIN_WORDS), re for leftover patterns,
collections.Counter for boilerplate discovery and duplicates, hashlib for duplicate text,
transformers AutoTokenizer (bge's own tokenizer) for real token counts, statistics.

Run:  python chunk.py && python eval_chunking.py
"""
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from chunk import MIN_WORDS, is_noise, page_chunks

PAGES = Path("data/pages.jsonl")
CHUNKS = Path("data/chunks.jsonl")
TOKEN_LIMIT = 512   # bge-small-en-v1.5 max input; anything longer is cut off silently

LEFTOVERS = {      # pattern -> (what it is, must be zero?)  all case-insensitive
    r"Contains Nonbinding Recommendations": ("FDA header", True),
    r"Draft\s*[\u2013\u2014-]\s*Not\s+for\s+Implementation": ("draft header", True),
    r"\.{4,}": ("dot leaders", True),
    # Mentions, not noise: real guidance text can talk about a submission's
    # "table of contents" or the OMB notice. Shown for review, never a failure.
    r"table\s+of\s+contents": ("ToC mentions (review)", False),
    r"OMB control number": ("OMB mentions (review)", False),
}


def tag(ok):
    return "PASS" if ok else "WARN"


def token_counter():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
        return (lambda t: len(tok(t)["input_ids"])), "bge tokenizer"
    except Exception:
        return (lambda t: int(len(t.split()) * 1.3)), "estimate (words x 1.3)"


def main():
    pages = [json.loads(line) for line in PAGES.open()]
    chunks = [json.loads(line) for line in CHUNKS.open()]
    chunked_pages = {(c["doc"], c["page"]) for c in chunks}

    # 1. Page fate
    noise = short = done = 0
    lost = []
    for p in pages:
        if is_noise(p["text"]):
            noise += 1
        elif not page_chunks(p["text"]):
            short += 1
        elif (p["doc"], p["page"]) in chunked_pages:
            done += 1
        else:
            lost.append(f'{p["doc"][:40]} p{p["page"]}')
    print(f"== 1. Page fate ({len(pages)} pages with text) ==")
    print(f"  chunked {done} | skipped as noise {noise} | skipped as short (<{MIN_WORDS} words) {short}")
    print(f"  lost (real text, no chunks): {len(lost)}  [{tag(not lost)}]  {lost[:5]}")

    # 2. Leftovers inside chunks
    print(f"\n== 2. Leftovers inside chunks ({len(chunks)} chunks) ==")
    for pattern, (name, must_be_zero) in LEFTOVERS.items():
        hits = [c for c in chunks if re.search(pattern, c["text"], re.I)]
        docs = len({c["doc"] for c in hits})
        verdict = tag(not hits) if must_be_zero else "info"
        print(f"  {name:22} {len(hits):4} chunks in {docs:2} docs  [{verdict}]")

    # 2b. Margin line numbers: 5+ consecutive increasing small integers inside one chunk
    def line_number_run(text):
        ints = [int(t) for t in text.split() if t.isdigit() and len(t) <= 4]
        best = cur = 1
        for a, b in zip(ints, ints[1:]):
            cur = cur + 1 if b == a + 1 else 1
            best = max(best, cur)
        return best >= 5
    ln_hits = [c for c in chunks if line_number_run(c["text"])]
    print(f"  {'margin line numbers':22} {len(ln_hits):4} chunks in {len({c['doc'] for c in ln_hits}):2} docs"
          f"  [{tag(not ln_hits)}]")
    glyphs = [c for c in chunks if re.search(r"[\ue000-\uf8ff]", c["text"])]
    print(f"  {'symbol-font glyphs':22} {len(glyphs):4} chunks in {len({c['doc'] for c in glyphs}):2} docs"
          f"  [{tag(not glyphs)}]")

    # 3. Boilerplate discovery: short lines that repeat on many pages
    line_pages = Counter()
    for p in pages:
        lines = {re.sub(r"\s+", " ", ln).strip() for ln in p["text"].splitlines()}
        line_pages.update(ln for ln in lines if 3 <= len(ln) <= 80 and not ln.isdigit())
    print("\n== 3. Boilerplate candidates (same line on 15+ pages) ==")
    for line, n in line_pages.most_common(10):
        if n >= 15:
            print(f"  {n:4} pages | {line!r}")

    # 4. Size
    count, how = token_counter()
    words = [len(c["text"].split()) for c in chunks]
    tokens = [count(c["text"]) for c in chunks]
    over = sum(t > TOKEN_LIMIT for t in tokens)
    print(f"\n== 4. Chunk size (tokens by {how}) ==")
    print(f"  words : min {min(words)} | median {statistics.median(words):.0f} | max {max(words)}")
    print(f"  tokens: min {min(tokens)} | median {statistics.median(tokens):.0f} | max {max(tokens)}")
    print(f"  over {TOKEN_LIMIT} tokens (truncated when embedded): {over}  [{tag(over == 0)}]")
    print(f"  small chunks (<60 words, a page's last window): {sum(w < 60 for w in words)}")

    # 5. Duplicates
    dup = sum(n - 1 for n in Counter(hashlib.sha256(c["text"].encode()).hexdigest()
                                     for c in chunks).values() if n > 1)
    print(f"\n== 5. Duplicate chunks: {dup}  [{tag(dup == 0)}]")

    # 6. Metadata
    missing = sum(not all(c.get(k) for k in ("chunk_id", "doc", "page", "text")) for c in chunks)
    dup_ids = sum(n - 1 for n in Counter(c["chunk_id"] for c in chunks).values() if n > 1)
    print(f"== 6. Metadata: missing fields {missing} [{tag(missing == 0)}] | duplicate ids {dup_ids} [{tag(dup_ids == 0)}]")

    # 7. Mid-sentence endings
    mid = sum(not c["text"].rstrip().endswith((".", "?", "!", ":", ";", ")", '"')) for c in chunks)
    print(f"== 7. Chunks ending mid-sentence: {mid}/{len(chunks)} ({100 * mid / len(chunks):.0f}%)  [info]")


if __name__ == "__main__":
    main()