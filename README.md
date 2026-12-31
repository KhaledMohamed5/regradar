# UNECE RAG

Ask a question about vehicle regulations in plain English, get an answer with the page it came from.

This is a small retrieval-augmented generation (RAG) service over six UNECE regulations
(R79 steering, R152 AEBS, R155 cyber security, R156 software update, R157 ALKS, R13-H braking),
327 pages in total. It runs offline with no API key: a keyword retriever answers by itself, and
if you have Ollama installed a local LLM writes the answer from the same retrieved pages.

```
question -> retrieve top 4 chunks (doc + page) -> answer with citations -> FastAPI JSON
```

## Results

50 hand-written questions, one expected page each, spread over all six regulations. Same question
set for both rows, `python eval/run_eval.py --k 4`.

| backend | hit@1 | hit@4 | answer cites the expected page | MRR | latency p50 / p95 |
|---|---|---|---|---|---|
| lexical (BM25, no model) | 26/50 (52%) | 42/50 (84%) | 36/50 (72%) | 0.653 | 1.5 ms / 4.8 ms |
| ollama (nomic-embed-text + qwen2.5:0.5b) | 22/50 (44%) | 38/50 (76%) | 0/50 (0%) | 0.568 | 10,361 ms / 15,058 ms |

The second row is not the better one, and that is the result:

- Dense retrieval was **worse** than keyword retrieval on this corpus (hit@4 76% against 84%).
  The corpus is 921 chunks of legal text with near-duplicate wording across annexes, and BM25
  with a phrase bonus keeps the page that defines the term ahead of the pages that repeat it.
- Generated answers cited nothing: the 0.5B model writes fluent prose and ignores the
  "(R157 p.10)" instruction. The `citations` array in the response is still the retrieved
  evidence, so the API output stays checkable; the answer text is not.
- Latency is end to end per question on 2 CPU cores with no GPU. A 3B model could not be loaded
  on that machine at all (1.9 GB RAM, no swap), so 0.5B is what these numbers describe.

Per-question output: [docs/eval_output.txt](docs/eval_output.txt) and
[docs/eval_output_ollama.txt](docs/eval_output_ollama.txt). JSON: `eval/results.json` and
`eval/results_ollama.json`.

Because of that, `RAG_BACKEND=auto` prefers the keyword path unless an embedding index and both
Ollama models are present, and the dense path is documented as experimental.

## Example

```console
$ curl -s -X POST http://localhost:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question":"What is the maximum speed at which the ALKS is permitted to operate?"}'
{
  "question": "What is the maximum speed at which the ALKS is permitted to operate?",
  "answer": "The maximum speed up to which the system is permitted to operate is 130 km/h. (R157 p.10) ...",
  "citations": [
    {"doc": "R157", "page": 10, "score": 17.552, "snippet": "The maximum speed up to which the system is permitted to operate is 130 km/h."},
    {"doc": "R157", "page": 44, "score": 11.54, "snippet": "..."}
  ],
  "backend": "lexical",
  "latency_ms": 4
}
```

Interactive API docs: <http://localhost:8000/docs> after start.

## Quick start (no model, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_docs.py     # 6 PDFs -> data/pdfs/ (about 30 MB)
python scripts/extract_pages.py     # PDFs -> data/pages.jsonl.gz
python scripts/build_index.py       # pages -> data/index/chunks.jsonl

uvicorn app.main:app --reload
```

The repo already ships `data/pages.jsonl.gz` and `data/index/chunks.jsonl`, so you can skip the
first three commands and go straight to `uvicorn`.

Ask from the terminal:

```bash
python scripts/ask.py "What braking demand must the AEBS make when an imminent collision is detected?"
```

## With Ollama (local LLM)

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python scripts/build_index.py --backend ollama   # writes data/index/vectors.npy
RAG_BACKEND=ollama uvicorn app.main:app --reload
```

With `RAG_BACKEND=auto` (the default) the service uses Ollama only when three things are true:
the server answers on `http://localhost:11434`, an embedding index exists at `data/index/vectors.npy`,
and both `nomic-embed-text` and the generation model are pulled. Otherwise it falls back to keyword
retrieval. The dense path is experimental: see Results for what it actually scored here.
The fallback is deliberate: the demo never fails just because a model is missing.

## With Docker

```bash
docker compose up --build
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is required for a cyber security management system?"}'
```

The image builds the keyword index at build time, so it starts without any model.
`docker compose --profile llm up` also starts an Ollama container if you want the local model.

## Evaluation

```bash
python eval/run_eval.py --k 4
```

`eval/questions.jsonl` holds 50 questions with the document and page that contain the answer.
The script reports hit@1, hit@k, MRR and whether the answer text cites the expected page, and
writes `eval/results.json`.

## How it works

1. `scripts/download_docs.py` fetches the six regulations as PDFs from the EU Official Journal
   (the Publications Office republishes the UNECE texts verbatim).
2. `scripts/extract_pages.py` turns each PDF page into one JSON row: `doc`, `page`, `text`.
   Keeping the page number on every row is what makes citations possible.
3. `scripts/build_index.py` splits every page into ~1100-character chunks that never cross a page
   boundary, and optionally embeds them with Ollama. The current build makes 921 chunks.
4. `app/retriever.py` ranks chunks with BM25 (keyword) or cosine similarity (embeddings).
5. `app/generator.py` builds a prompt from the top chunks and asks llama3.2 for an answer with
   `(R157 p.6)` style citations. Without a model it returns the best-matching sentences, already cited.
6. `app/main.py` exposes `GET /health` and `POST /ask`.

## Layout

```
app/            config, corpus loader, retriever, generator, FastAPI app
scripts/        download, extract, build_index, ask (CLI)
eval/           50 questions + runner + both result files
data/           docs.json (sources), pages.jsonl.gz (page text), index/ (chunks)
docs/           example output, evaluation output, RUNNING.md (clone, run, eval)
```

## The documents

| id | regulation | source | pages |
|---|---|---|---|
| R155 | Cyber security and CSMS | OJ L 82, 9.3.2021, p. 30 | 30 |
| R156 | Software update and SUMS | OJ L 82, 9.3.2021, p. 60 | 15 |
| R157 | Automated Lane Keeping Systems, 01 series as amended | UNECE ECE/TRANS/505/Rev.3/Add.156/Amend.4, 3.3.2023 | 101 |
| R152 | Advanced Emergency Braking | OJ L, 27.9.2024, 2024/2497 | 38 |
| R079 | Steering equipment | OJ L, 10.1.2025, 2025/3 | 83 |
| R13-H | Braking of passenger cars | OJ L, 24.2.2023, 2023/401 | 60 |

The PDFs are not committed (about 34 MB). Run `python scripts/download_docs.py` to fetch them;
`data/pages.jsonl.gz` is committed so the index can be rebuilt without them.

R157 is the current revision: the 01 series (in force since 4 January 2023) raises the permitted
ALKS speed to 130 km/h, and the text here is the consolidated amendment 4 document from UNECE.
The other five come from the EU Official Journal. When the R157 text changed, four evaluation
questions moved to new pages and one was rewritten for the new 130 km/h limit; the numbers below
are from the current corpus, not the old one.

## Limits

- 50 questions is still a small sample; the hit rates are indicative, not a benchmark.
- The offline answer is extractive: it quotes sentences, it does not reason.
- Chunking is fixed-size with no reranker, so a question whose wording misses the regulation's
  vocabulary can still retrieve the wrong page.
- Answers are limited to what the six documents say; the model is instructed to answer
  `NOT_IN_CONTEXT` otherwise.

## Licence

MIT for the code (see [LICENSE](LICENSE)). The regulation texts are UN/ECE texts republished in
the Official Journal of the European Union and are not covered by that licence.
