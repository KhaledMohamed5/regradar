# Running this project

A local RAG assistant over six UNECE vehicle regulations (R79, R152, R155, R156, R157, R13-H;
327 pages). Ask a question, get an answer with the page it came from. No API key, no account:
the default backend is a keyword retriever, and an optional local LLM writes the answer.

## Clone and run

```bash
git clone https://github.com/KhaledMohamed5/unece-rag.git
cd unece-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The page text and the chunk index are committed, so there is nothing to download or build first.
The service listens on <http://localhost:8000>, with interactive docs at
<http://localhost:8000/docs>.

Ask a question:

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the maximum speed at which the ALKS is permitted to operate?"}'
```

```json
{
  "answer": "The maximum speed up to which the system is permitted to operate is 130 km/h. (R157 p.10) ...",
  "citations": [{"doc": "R157", "page": 10, "score": 17.552, "snippet": "The maximum speed up to which the system is permitted to operate is 130 km/h."}],
  "backend": "lexical",
  "latency_ms": 4
}
```

## Run the evaluation

```bash
python eval/run_eval.py --k 4
```

50 questions with a known answer page; it reports hit@1, hit@4, MRR, whether the answer cites the
expected page, and latency. Current numbers and their limits are in the README's Results section.

## Optional: local models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python scripts/build_index.py --backend ollama
RAG_BACKEND=ollama uvicorn app.main:app --reload
```

The dense path is experimental: on the machine where it was measured it scored below the keyword
retriever (hit@4 76% against 84%), and a 0.5B model produced answers without citations. See the
README before relying on it.

## Optional: Docker

```bash
docker compose up --build
```

The image builds the keyword index at build time and serves on port 8000.

## Rebuilding the corpus from the PDFs

```bash
python scripts/download_docs.py   # six PDFs into data/pdfs/ (about 34 MB)
python scripts/extract_pages.py   # PDFs -> data/pages.jsonl.gz
python scripts/build_index.py     # pages -> data/index/chunks.jsonl
```
