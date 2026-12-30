"""Turns retrieved chunks into an answer with page citations.

With Ollama the answer is written by llama3.2 from the retrieved context only.
Without Ollama an extractive answer is built from the best-matching sentences,
so the service still returns something true and cited instead of failing.
"""
import json
import re
import urllib.error
import urllib.request
from typing import List, Sequence, Tuple

from . import config
from .corpus import Chunk
from .retriever import tokenize

PROMPT_TEMPLATE = """You answer questions about UNECE vehicle regulations.

Rules:
- Use only the numbered context blocks below.
- Cite the block after each sentence like (R157 p.12).
- If the blocks do not contain the answer, reply exactly: NOT_IN_CONTEXT
- Answer in at most five sentences, plain text, no markdown.

Context:
{context}

Question: {question}
Answer:"""

SENTENCE_RE = re.compile(r"(?<=[.;:])\s+")


def build_prompt(question: str, hits: Sequence[Tuple[Chunk, float]]) -> str:
    blocks = []
    for i, (chunk, _score) in enumerate(hits, start=1):
        blocks.append(f"[{i}] {chunk.doc} page {chunk.page}\n{chunk.text.strip()}")
    return PROMPT_TEMPLATE.format(context="\n\n".join(blocks), question=question.strip())


def generate_with_ollama(question: str, hits, timeout: float = 180.0) -> str:
    payload = json.dumps(
        {
            "model": config.LLM_MODEL,
            "prompt": build_prompt(question, hits),
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 220},
        }
    ).encode()
    req = urllib.request.Request(
        f"{config.OLLAMA_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    answer = (body.get("response") or "").strip()
    if answer == "NOT_IN_CONTEXT" or not answer:
        return "The retrieved pages do not contain the answer to this question."
    return answer


def _best_sentences(question: str, hits, max_sentences: int = 3) -> List[str]:
    """Extractive fallback: pick the sentences that share the most rare words with the question."""
    terms = set(tokenize(question))
    if not terms:
        return []
    scored = []
    for chunk, _score in hits:
        for sentence in SENTENCE_RE.split(chunk.text):
            sentence = " ".join(sentence.split())
            if len(sentence) < 40 or sentence.lower().startswith(("figure", "table", "reference")):
                continue
            overlap = len(terms & set(tokenize(sentence)))
            if overlap >= 2:
                scored.append((overlap, f"{sentence} ({chunk.doc} p.{chunk.page})"))
    if not scored:
        return []
    scored.sort(key=lambda pair: -pair[0])
    picked, seen = [], set()
    for _score, sentence in scored:
        key = sentence[:70].lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append(sentence)
        if len(picked) == max_sentences:
            break
    return picked


def best_sentence(question: str, chunk: Chunk, max_chars: int = 260) -> str:
    """The sentence inside a chunk that answers the question best.

    Citations show this instead of the chunk's opening words, so the evidence
    under an answer is the line the answer came from.
    """
    terms = set(tokenize(question))
    sentences = [" ".join(part.split()) for part in SENTENCE_RE.split(chunk.text)]
    sentences = [s for s in sentences if len(s) > 25]
    if not sentences:
        return " ".join(chunk.text.split())[:max_chars]
    scored = []
    for sentence in sentences:
        overlap = len(terms & set(tokenize(sentence)))
        scored.append((overlap, sentence))
    scored.sort(key=lambda pair: -pair[0])
    return scored[0][1][:max_chars]


def extractive_answer(question: str, hits) -> str:
    sentences = _best_sentences(question, hits)
    if not sentences:
        return "The retrieved pages do not contain the answer to this question."
    return " ".join(sentences)
