"""HTTP layer. Two endpoints matter: GET /health and POST /ask."""
import time
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import config, corpus, generator, retriever


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["When must an ALKS issue a transition demand?"])
    k: Optional[int] = Field(None, ge=1, le=10, description="how many chunks to retrieve")


class Citation(BaseModel):
    doc: str
    page: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[Citation]
    backend: str
    latency_ms: int


app = FastAPI(
    title="RegRadar",
    version="1.0.0",
    description="RegRadar: ask questions about UNECE vehicle regulations (R79, R152, R155, R156, R157, R13-H) and get answers with page citations.",
)

STATE = {}


@app.on_event("startup")
def load_index() -> None:
    chunks = corpus.load_chunks()
    vectors = corpus.load_vectors()

    backend = config.BACKEND
    if backend == "auto":
        # Dense is experimental: only use it when the index has vectors AND both models are pulled.
        models = retriever.ollama_models() if vectors is not None else set()
        ready = config.LLM_MODEL.split(":")[0] in models and config.EMBED_MODEL.split(":")[0] in models
        backend = "ollama" if ready else "lexical"
    if backend == "ollama" and vectors is None:
        raise RuntimeError(
            "RAG_BACKEND=ollama but the index has no vectors. Run: python scripts/build_index.py --backend ollama"
        )

    STATE["chunks"] = chunks
    STATE["backend"] = backend
    STATE["retriever"] = retriever.Dense(chunks, vectors) if backend == "ollama" else retriever.BM25(chunks)
    print(f"index ready: {len(chunks)} chunks, backend={backend}")


@app.get("/health")
def health() -> dict:
    docs = corpus.load_docs()
    return {
        "status": "ok",
        "backend": STATE.get("backend"),
        "chunks": len(STATE.get("chunks", [])),
        "documents": [{"id": d["id"], "title": d["title"], "oj": d["oj"]} for d in docs],
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    started = time.perf_counter()
    k = request.k or config.TOP_K
    retriever_obj = STATE["retriever"]
    backend = STATE["backend"]

    if backend == "ollama":
        query_vector = retriever.embed_text(request.question)
        hits = retriever_obj.search(query_vector, k=k)
        answer = generator.generate_with_ollama(request.question, hits)
    else:
        hits = retriever_obj.search(request.question, k=k)
        answer = generator.extractive_answer(request.question, hits)

    citations = [
        Citation(
            doc=chunk.doc,
            page=chunk.page,
            score=round(score, 3),
            snippet=generator.best_sentence(request.question, chunk),
        )
        for chunk, score in hits
    ]
    return AskResponse(
        question=request.question,
        answer=answer,
        citations=citations,
        backend=backend,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
