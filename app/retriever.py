"""Two retrievers behind one interface.

BM25 is a keyword score that needs no model, so the demo always runs.
The dense retriever uses Ollama embeddings and is better at paraphrases.
"""
import math
import re
import urllib.error
import urllib.request
import json
from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np

from . import config
from .corpus import Chunk

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")

STOPWORDS = set(
    """a an and are as at be been being but by can could do does for from had has have
    if in into is it its may must not of on or other shall should such than that the
    their them then there these they this those to under upon was were what when where
    which while who will with within would""".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens with stopwords removed. Good enough for regulation text."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25:
    """Classic keyword ranking (Okapi BM25). No model, no network, deterministic.

    A small bonus is added when two query words appear next to each other in a
    chunk, which keeps definition questions ("what is a transition demand")
    anchored to the sentence that actually defines the term.
    """

    PHRASE_WEIGHT = 0.6

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(c.text)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.flat_text = [" ".join(c.text.lower().split()) for c in self.chunks]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths))

        doc_freq = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def search(self, query: str, k: int = 4) -> List[Tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = []
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
            if score <= 0:
                continue
            for first, second in zip(terms, terms[1:]):
                if f"{first} {second}" in self.flat_text[i]:
                    score += self.PHRASE_WEIGHT * (self.idf.get(first, 0.0) + self.idf.get(second, 0.0))
            scored.append((score, i))
        scored.sort(reverse=True)
        return [(self.chunks[i], float(s)) for s, i in scored[:k]]


class Dense:
    """Cosine similarity over Ollama embeddings."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray):
        self.chunks = list(chunks)
        if len(vectors) != len(self.chunks):
            raise ValueError(f"{len(vectors)} vectors for {len(self.chunks)} chunks - rebuild the index")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.maximum(norms, 1e-8)

    def search(self, query_vector: Sequence[float], k: int = 4) -> List[Tuple[Chunk, float]]:
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        sims = self.vectors @ q
        order = np.argsort(-sims)[:k]
        return [(self.chunks[int(i)], float(sims[int(i)])) for i in order]


def ollama_is_up(timeout: float = 1.5) -> bool:
    """A cheap health probe so the app can pick a backend by itself."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_URL}/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def ollama_models(timeout: float = 2.0) -> set:
    """Names of the models pulled locally, so auto mode never picks a backend that cannot answer."""
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_URL}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError, TimeoutError):
        return set()
    return {str(model.get("name", "")).split(":")[0] for model in data.get("models", [])}


def embed_text(text: str, timeout: float = 120.0) -> List[float]:
    """One embedding from Ollama (nomic-embed-text by default)."""
    payload = json.dumps({"model": config.EMBED_MODEL, "prompt": text}).encode()
    req = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    return body["embedding"]
