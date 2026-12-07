import json, re
from pathlib import Path

PAGES = Path("data/pages.jsonl")
OUT = Path("data/chunks.jsonl")

CHUNK_WORDS = 250   # ~ 1-2 paragraphs: big enough for context, small enough to be precise
OVERLAP = 50        # repeat 50 words between chunks so a sentence cut at a boundary isn't lost
MIN_WORDS = 40      # skip tiny pages (form numbers, blank-ish pages)

def clean(text: str) -> str:
    text = text.replace("Contains Nonbinding Recommendations", " ")  # FDA page header
    text = re.sub(r"\.{4,}", " ", text)                              # ToC dot leaders
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def is_noise(raw: str) -> bool:
    return "Table of Contents" in raw or raw.count("....") > 5

def split_words(words, size, overlap):
    step = size - overlap
    for start in range(0, len(words), step):
        yield words[start:start + size]
        if start + size >= len(words):
            break

def chunk():
    count = 0
    with PAGES.open() as fin, OUT.open("w") as fout:
        for line in fin:
            page = json.loads(line)
            if is_noise(page["text"]):
                continue
            words = clean(page["text"]).split()
            if len(words) < MIN_WORDS:
                continue
            for i, piece in enumerate(split_words(words, CHUNK_WORDS, OVERLAP)):
                rec = {
                    "chunk_id": f'{page["doc_hash"][:12]}-p{page["page"]}-c{i}',
                    "doc": page["doc"],
                    "doc_hash": page["doc_hash"],
                    "page": page["page"],
                    "text": " ".join(piece),
                }
                fout.write(json.dumps(rec) + "\n")
                count += 1
    print(f"{count} chunks written")

if __name__ == "__main__":
    chunk()
