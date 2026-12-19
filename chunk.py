import json, re
from pathlib import Path

PAGES = Path("data/pages.jsonl")
OUT = Path("data/chunks.jsonl")

CHUNK_WORDS = 250   # ~ 1-2 paragraphs: big enough for context, small enough to be precise
OVERLAP = 50        # repeat 50 words between chunks so a sentence cut at a boundary isn't lost
MIN_WORDS = 40      # skip tiny pages (form numbers, blank-ish pages)
MAX_TOKENS = 500    # bge-small's limit is 512 tokens; keep room for its [CLS] and [SEP] tokens

HEADERS = [
    r"Contains Nonbinding Recommendations",                   # FDA page header
    r"Draft\s*[\u2013\u2014-]\s*Not\s+for\s+Implementation",  # draft header, written with -, – or —
]

try:  # bge's own tokenizer (Hugging Face transformers), so the limit is measured in real tokens
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    def count_tokens(text: str) -> int:
        return len(_tok(text)["input_ids"])
except Exception:
    print("warning: bge tokenizer unavailable, estimating tokens as words x 1.3")
    def count_tokens(text: str) -> int:
        return int(len(text.split()) * 1.3)


def strip_layout_numbers(raw: str) -> str:
    """Remove margin line numbers and page numbers. Must run BEFORE whitespace is collapsed.
    Draft FDA guidances print a number on every line ("\n17 \n"). We drop a bare-number line
    only if it belongs to a run of 3+ consecutive increasing numbers (1, 2, 3...), or if it is
    among the first or last 3 non-empty lines of the page (a page number). A lone number in a table is kept."""
    lines = raw.split("\n")
    nums = {i: int(ln.strip()) for i, ln in enumerate(lines)
            if ln.strip().isdigit() and len(ln.strip()) <= 4}
    order = sorted(nums)
    drop, run = set(), [order[0]] if order else []
    for prev, cur in zip(order, order[1:]):
        if nums[cur] == nums[prev] + 1:
            run.append(cur)
        else:
            if len(run) >= 3:
                drop.update(run)
            run = [cur]
    if len(run) >= 3:
        drop.update(run)
    content = [i for i, ln in enumerate(lines) if ln.strip()]
    for edge in (content[:3] + content[-3:]):  # headers can come before the page number
        if edge in nums:
            drop.add(edge)                      # page number at the top or bottom
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def clean(text: str) -> str:
    text = re.sub(r"[\ue000-\uf8ff]", " ", text)                     # symbol-font bullets (e.g. \uf0a7)
    for header in HEADERS:
        text = re.sub(header, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\.{4,}", " ", text)                              # ToC dot leaders
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_noise(raw: str) -> bool:
    # A ToC page has "Table of Contents" as its OWN line, in any case.
    # Matching the phrase anywhere would also drop real pages that only mention it.
    toc_heading = re.search(r"^\s*table\s+of\s+contents\s*$", raw, re.IGNORECASE | re.MULTILINE)
    return bool(toc_heading) or raw.count("....") > 5


def split_words(words, size, overlap):
    step = size - overlap
    for start in range(0, len(words), step):
        yield words[start:start + size]
        if start + size >= len(words):
            break


def fit_tokens(words):
    """If a word window is over MAX_TOKENS, split it in half until every piece fits."""
    if len(words) <= 1 or count_tokens(" ".join(words)) <= MAX_TOKENS:
        return [words]
    mid = len(words) // 2
    return fit_tokens(words[:mid]) + fit_tokens(words[mid:])


def page_chunks(raw: str):
    """All chunking rules for one page, in one place (used by chunk.py and sync.py).
    Returns the chunk texts, or [] if the page is skipped."""
    if is_noise(raw):
        return []
    words = clean(strip_layout_numbers(raw)).split()
    if len(words) < MIN_WORDS:
        return []
    return [" ".join(piece)
            for window in split_words(words, CHUNK_WORDS, OVERLAP)
            for piece in fit_tokens(window)]


def chunk():
    count = 0
    with PAGES.open() as fin, OUT.open("w") as fout:
        for line in fin:
            page = json.loads(line)
            for i, text in enumerate(page_chunks(page["text"])):
                rec = {
                    "chunk_id": f'{page["doc_hash"][:12]}-p{page["page"]}-c{i}',
                    "doc": page["doc"],
                    "doc_hash": page["doc_hash"],
                    "page": page["page"],
                    "text": text,
                }
                fout.write(json.dumps(rec) + "\n")
                count += 1
    print(f"{count} chunks written")

if __name__ == "__main__":
    chunk()