"""Step 2: pages.jsonl.gz -> chunks (+ embeddings when Ollama is running).

Chunks never cross a page boundary, so every chunk can be cited as doc + page.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config, retriever  # noqa: E402


def chunk_page(text: str, size: int, overlap: int):
    """Split one page into pieces of about `size` characters.

    Paragraph breaks are kept when possible; long paragraphs fall back to
    character windows so nothing is lost.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for paragraph in paragraphs:
        candidate = f"{current}\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n{paragraph}".strip() if tail else paragraph
        else:
            current = paragraph
        while len(current) > size:
            cut = current.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            chunks.append(current[:cut].strip())
            current = current[max(0, cut - overlap):].strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) > 40]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["auto", "lexical", "ollama"], default="auto")
    parser.add_argument("--size", type=int, default=config.CHUNK_CHARS)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    import gzip

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = []
    with gzip.open(config.PAGES_FILE, "rt", encoding="utf-8") as fh:
        for line in fh:
            page = json.loads(line)
            for number, piece in enumerate(chunk_page(page["text"], args.size, args.overlap)):
                chunks.append(
                    {
                        "id": f"{page['doc']}-p{page['page']}-c{number}",
                        "doc": page["doc"],
                        "page": page["page"],
                        "text": piece,
                    }
                )

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks -> {config.CHUNKS_FILE}")

    backend = args.backend
    if backend == "auto":
        backend = "ollama" if retriever.ollama_is_up() else "lexical"

    has_vectors = False
    if backend == "ollama":
        import numpy as np

        vectors = []
        for i, chunk in enumerate(chunks, start=1):
            vectors.append(retriever.embed_text(chunk["text"]))
            if i % 25 == 0 or i == len(chunks):
                print(f"embedded {i}/{len(chunks)}")
        matrix = np.asarray(vectors, dtype=np.float32)
        np.save(config.VECTORS_FILE, matrix)
        has_vectors = True
        print(f"vectors {matrix.shape} -> {config.VECTORS_FILE}")
    else:
        if config.VECTORS_FILE.exists():
            config.VECTORS_FILE.unlink()
        print("lexical backend: no vectors written (BM25 needs none)")

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend,
        "has_vectors": has_vectors,
        "embed_model": config.EMBED_MODEL if has_vectors else None,
        "chunk_chars": args.size,
        "chunk_overlap": args.overlap,
        "chunks": len(chunks),
    }
    config.INDEX_META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
