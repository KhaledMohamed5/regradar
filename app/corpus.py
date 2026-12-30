"""Loads the chunk index that scripts/build_index.py wrote to data/index/."""
import json
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import config


@dataclass
class Chunk:
    """One piece of a regulation page. doc + page is what a citation needs."""
    id: str
    doc: str
    page: int
    text: str


def load_chunks() -> List[Chunk]:
    if not config.CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"no index at {config.CHUNKS_FILE}. Run: python scripts/build_index.py"
        )
    chunks = []
    with open(config.CHUNKS_FILE, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            chunks.append(Chunk(id=row["id"], doc=row["doc"], page=int(row["page"]), text=row["text"]))
    return chunks


def load_vectors() -> Optional[np.ndarray]:
    if config.VECTORS_FILE.exists():
        return np.load(config.VECTORS_FILE)
    return None


def load_docs() -> List[dict]:
    if not config.DOCS_FILE.exists():
        return []
    return json.loads(config.DOCS_FILE.read_text(encoding="utf-8"))
