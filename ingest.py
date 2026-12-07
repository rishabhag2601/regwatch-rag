import json, hashlib
from pathlib import Path
import fitz  # PyMuPDF

RAW = Path("data/raw")
OUT = Path("data/pages.jsonl")

def file_hash(path: Path) -> str:
    # SHA-256 of the file: if it changes, we know to re-index this document
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ingest():
    with OUT.open("w") as f:
        for pdf in sorted(RAW.glob("*.pdf")):
            h = file_hash(pdf)
            doc = fitz.open(pdf)
            for i, page in enumerate(doc, start=1):
                text = page.get_text().strip()
                if text:  # skip blank pages
                    record = {"doc": pdf.name, "doc_hash": h, "page": i, "text": text}
                    f.write(json.dumps(record) + "\n")
            print(f"{pdf.name}: {len(doc)} pages")

if __name__ == "__main__":
    ingest()
