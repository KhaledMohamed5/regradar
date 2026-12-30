"""Step 1: PDF -> data/pages.jsonl.gz, one row per page.

Keeping the page number on every row is what makes citations possible later.
"""
import gzip
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402


TOC_LINE = re.compile(r"(\.\s*){4,}")


def clean(text: str) -> str:
    """Drop the line noise a PDF leaves behind, keep paragraph breaks.

    Table-of-contents lines are dropped: a page of dotted leaders matches almost
    any keyword and would push real answers out of the results.
    """
    lines = [" ".join(line.split()) for line in (text or "").splitlines()]
    kept = [
        line
        for line in lines
        if line and not TOC_LINE.search(line) and not re.fullmatch(r"[\d\s\.]+", line)
    ]
    return "\n".join(kept)


def main() -> None:
    docs = json.loads(config.DOCS_FILE.read_text(encoding="utf-8"))
    config.PAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with gzip.open(config.PAGES_FILE, "wt", encoding="utf-8") as out:
        for doc in docs:
            pdf_path = config.PDF_DIR / doc["pdf"]
            if not pdf_path.exists():
                raise SystemExit(f"missing {pdf_path}. Run: python scripts/download_docs.py")
            reader = PdfReader(str(pdf_path))
            for number, page in enumerate(reader.pages, start=1):
                text = clean(page.extract_text() or "")
                if not text:
                    continue
                out.write(json.dumps({"doc": doc["id"], "page": number, "text": text}, ensure_ascii=False) + "\n")
                total += 1
            print(f"{doc['id']}: {len(reader.pages)} pages")
    print(f"wrote {total} pages to {config.PAGES_FILE}")


if __name__ == "__main__":
    main()
