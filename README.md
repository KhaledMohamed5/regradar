# RegRadar

**RegRadar: a citation-grounded RAG assistant over UNECE vehicle regulations.**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![Evaluation](https://img.shields.io/badge/eval-50%20questions-6f42c1)](#results)
[![License](https://img.shields.io/badge/license-MIT-3DA639)](LICENSE)

A question-answering service over six UNECE vehicle regulations. You ask a question in plain
English and get an answer with the page it came from, so the claim can be checked instead of
trusted.

Vehicle regulations are long, heavily cross-referenced PDFs. The paragraph that answers a question
is usually a few lines buried in a hundred pages of definitions, annexes and amendments, and the
useful answer is not the sentence alone but the sentence plus its location. This project does that
lookup locally: no API key, no account, and a default backend that runs without any model at all.

- 6 regulations (R79, R152, R155, R156, R157, R13-H), 327 pages, 921 indexed chunks.
- `POST /ask` returns an answer, ranked citations (`doc`, `page`, `snippet`, `score`) and the
  backend that produced it.
- Keyword retrieval by default; optional local embeddings and a local LLM through Ollama.
- FastAPI service, Docker image, and a 50-question evaluation set with the numbers below.

## Results

Fifty hand-written questions, one expected page each, spread across all six regulations. Both rows
use the same set and `--k 4`; the second row was run with `--backend ollama`.

| backend | hit@1 | hit@4 | answer cites the expected page | MRR | latency p50 / p95 |
|---|---|---|---|---|---|
| lexical (BM25, no model) | 26/50 (52%) | 42/50 (84%) | 36/50 (72%) | 0.653 | 1.5 ms / 4.8 ms |
| ollama (nomic-embed-text + qwen2.5:0.5b) | 22/50 (44%) | 38/50 (76%) | 0/50 (0%) | 0.568 | 10,361 ms / 15,058 ms |

The second row is not the better one, and that is the result worth reading:

- Dense retrieval scored **below** keyword retrieval here (hit@4 76% against 84%). The corpus is
  921 chunks of legal text with near-duplicate wording across annexes; BM25 with a phrase bonus
  keeps the page that defines a term ahead of the pages that merely repeat it.
- Generated answers carried no citations at all: the 0.5B model writes fluent prose and ignores
  the `(R157 p.10)` instruction. The `citations` array in the response is still the retrieved
  evidence, so the API output remains checkable; the answer text does not.
- Latency is end to end per question on 2 vCPU with no GPU. A 3B model could not be loaded on that
  machine at all (1.9 GB RAM, no swap), so 0.5B is the model these numbers describe.

Per-question output: [docs/eval_output.txt](docs/eval_output.txt) and
[docs/eval_output_ollama.txt](docs/eval_output_ollama.txt). Raw results: `eval/results.json` and
`eval/results_ollama.json`.

Because of this, `RAG_BACKEND=auto` stays on the keyword path unless an embedding index and both
Ollama models are present. The dense path is marked experimental everywhere it appears.

## Architecture

```mermaid
flowchart TD
    A["PDFs<br/>data/pdfs/"] -->|"scripts/download_docs.py"| B["data/pages.jsonl.gz<br/>one row per page: doc, page, text"]
    B -->|"scripts/extract_pages.py"| C["data/index/chunks.jsonl<br/>about 1100 chars, 160 overlap, never across a page"]
    C -.->|"build_index.py --backend ollama"| V["data/index/vectors.npy<br/>nomic-embed-text, 768 dims"]
    C --> D{"retriever"}
    V -.-> D
    D -->|"BM25 + phrase bonus (default)"| E["top 4 chunks<br/>doc, page, score"]
    D -->|"cosine similarity"| E
    E --> F{"generator"}
    F -->|"no model: extractive, 3 sentences"| G["answer with (DOC p.PAGE) citations"]
    F -->|"Ollama /api/generate"| G
    G --> H["POST /ask JSON<br/>answer, citations, backend, latency_ms"]
```

**1. Corpus.** `scripts/download_docs.py` reads `data/docs.json` and fetches each regulation as a
PDF. Five come from the EU Official Journal, which republishes the UNECE texts verbatim; R157 is
the consolidated UNECE amendment document, because the current 01 series is what raised the
permitted ALKS speed to 130 km/h. `data/pdfs/` is not committed (13 MB); the extracted page text is.

**2. Page extraction.** `scripts/extract_pages.py` reads each PDF with pypdf and writes one row per
page. The page number travels with the text from this point on, which is what makes a citation
exact. Table-of-contents lines are dropped, since a page of dotted leaders matches almost any query
and would push real answers out of the results.

**3. Chunking.** `scripts/build_index.py` splits each page into pieces of about 1100 characters
with 160 characters of overlap, and a chunk never crosses a page boundary. A chunk that spanned two
pages could not be cited. Current build: 921 chunks from 327 pages.

**4. Retrieval.** `app/retriever.py` holds two implementations behind one interface.

- BM25 (k1 1.5, b 0.75) over a stop-word-filtered tokenizer, plus a phrase bonus of 0.6 when two
  query words appear next to each other in a chunk. The bonus keeps definition questions anchored
  to the sentence that defines the term.
- Cosine similarity over `nomic-embed-text` vectors (768 dimensions), built by the same script with
  `--backend ollama`.

**5. Answer.** `app/generator.py` builds a prompt from the top four chunks as numbered blocks, and
asks the local model for at most five sentences, with `(doc p.page)` after each claim, using only
the supplied context, and `NOT_IN_CONTEXT` when the answer is absent. Temperature 0.1,
`num_predict` 220. Without a model it falls back to extraction: the three sentences with the
highest overlap with the question, deduplicated, each already carrying its page.

**6. API.** `app/main.py` exposes `GET /health` (backend, chunk count, documents) and `POST /ask`
(question, optional `k`). Backend choice: `RAG_BACKEND=auto` uses Ollama only when the server
answers, `data/index/vectors.npy` exists, and both `nomic-embed-text` and the generation model are
pulled; otherwise it serves keyword retrieval.

| model | role | used for the numbers above |
|---|---|---|
| `nomic-embed-text` | embeddings, 768 dimensions | yes |
| `qwen2.5:0.5b` | generation | yes (only model that fits in 1.9 GB RAM) |
| `llama3.2` | generation, default name in `config.py` | no, could not be loaded on that machine |

### Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI /ask
    participant R as Retriever
    participant L as Local model (Ollama)
    C->>A: POST with the question
    A->>R: search, BM25 or embed the question and use cosine
    R-->>A: top 4 chunks with doc, page, score
    alt model present and backend allows it
        A->>L: /api/generate with 4 numbered context blocks
        L-->>A: answer text with (DOC p.PAGE)
    else no model
        A->>A: keep the 3 sentences with highest overlap
    end
    A-->>C: answer, citations, backend, latency_ms
```

## Run it

```bash
git clone https://github.com/KhaledMohamed5/regradar.git
cd regradar
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The page text and the chunk index are committed, so there is nothing to download or build first.
The service listens on <http://localhost:8000>; interactive API docs are at `/docs`.

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the maximum speed at which the ALKS is permitted to operate?"}'
```

```json
{
  "question": "What is the maximum speed at which the ALKS is permitted to operate?",
  "answer": "The maximum speed up to which the system is permitted to operate is 130 km/h. (R157 p.10) A specified maximum speed of more than 60 km/h shall be permitted only if the ALKS is capable of performing an MRM lane change according to paragraph 5.2.6. (R157 p.10) \"Specified maximum speed Vsmax\" means the maximum speed up to which an ACSF is designed to operate. (R079 p.6)",
  "citations": [
    {"doc": "R157", "page": 10, "score": 17.552, "snippet": "The maximum speed up to which the system is permitted to operate is 130 km/h."},
    {"doc": "R079", "page": 6, "score": 12.641, "snippet": "\"Specified maximum speed Vsmax\" means the maximum speed up to which an ACSF is designed to operate."},
    {"doc": "R157", "page": 44, "score": 11.54, "snippet": "Reference Following data sheets are pictorial examples of simulations which determines conditions under which ALKS travelling at a speed up to 60 km/h shall avoid a collision ..."},
    {"doc": "R079", "page": 6, "score": 10.785, "snippet": "speed up to which an ACSF is designed to operate."}
  ],
  "backend": "lexical",
  "latency_ms": 4
}
```

Or from the terminal: `python scripts/ask.py "What braking demand must the AEBS make when an imminent collision is detected?"`

## Optional: local models

<details>
<summary>Model setup: embeddings, generation, and the cost of building the index</summary>

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:0.5b          # or any model that fits your RAM
python scripts/build_index.py --backend ollama   # writes data/index/vectors.npy (not committed)
RAG_BACKEND=ollama uvicorn app.main:app --reload
```

Set `RAG_LLM_MODEL` if you use a different generation model. Building the embedding index takes
about 10 minutes for 921 chunks on 2 vCPU; embeddings are written to `data/index/vectors.npy`,
which is deliberately not committed. `RAG_BACKEND=auto` picks the dense path only when the server
answers and both models are pulled, so a machine without Ollama still serves keyword results.

</details>

## Docker

```bash
docker compose up --build
```

The image builds the keyword index at build time and serves on port 8000, so it starts with no
model. `docker compose --profile llm up` also starts an Ollama container if you want the local
model path; build the vectors inside the `api` container afterwards.

## Evaluation

```bash
python eval/run_eval.py --k 4                       # keyword
python eval/run_eval.py --backend ollama --k 4      # embeddings + generation
```

The set is 50 questions in `eval/questions.jsonl`, each with the document, the expected page, and
the evidence sentence the question was written from. Expected pages were resolved by searching the
corpus for that sentence, not typed by hand, so the page is always the page that contains the
evidence. Questions cover definitions, numeric limits, required processes and annex material.

| metric | meaning |
|---|---|
| hit@1 | the top-ranked chunk is on the expected page |
| hit@4 | any of the four retrieved chunks is on the expected page |
| answer cites the expected page | the answer text contains `(DOC p.PAGE)` for the expected page |
| MRR | mean reciprocal rank of the first correct page |
| latency p50 / p95 | wall time per question, retrieval plus answer |

<details>
<summary>Full evaluation output: both rows, per question</summary>

```
lexical   hit@1 26/50 (52.0%)   hit@4 42/50 (84.0%)   citations 36/50 (72.0%)   MRR 0.653   p50 1.5 ms / p95 4.8 ms
ollama    hit@1 22/50 (44.0%)   hit@4 38/50 (76.0%)   citations 0/50 (0.0%)    MRR 0.568   p50 10,361 ms / p95 15,058 ms
```

The per-question tables, one line each with the expected page, the top result and whether the
answer cited it, are in [docs/eval_output.txt](docs/eval_output.txt) (keyword) and
[docs/eval_output_ollama.txt](docs/eval_output_ollama.txt) (embeddings + generation). Raw JSON is in
`eval/results.json` and `eval/results_ollama.json`.

</details>

## Repository layout

<details>
<summary>What each directory holds</summary>

```
app/          config, corpus loader, retriever (BM25 + dense), generator, FastAPI app
scripts/      download_docs, extract_pages, build_index, ask (CLI)
eval/         questions.jsonl, run_eval.py, results.json, results_ollama.json
data/         docs.json (sources), pages.jsonl.gz (page text), index/ (chunks, optional vectors)
docs/         example output, both evaluation logs, RUNNING.md (clone, run, eval)
Dockerfile    python:3.12-slim image, builds the keyword index at build time
docker-compose.yml  the service, plus an optional Ollama profile
```

</details>

## Corpus

| id | regulation | source | pages |
|---|---|---|---|
| R155 | Cyber security and cyber security management system | OJ L 82, 9.3.2021, p. 30 | 30 |
| R156 | Software update and software update management system | OJ L 82, 9.3.2021, p. 60 | 15 |
| R157 | Automated Lane Keeping Systems, 01 series as amended | UNECE ECE/TRANS/505/Rev.3/Add.156/Amend.4, 3.3.2023 | 101 |
| R152 | Advanced emergency braking system | OJ L, 27.9.2024, 2024/2497 | 38 |
| R079 | Steering equipment | OJ L, 10.1.2025, 2025/3 | 83 |
| R13-H | Braking of passenger cars | OJ L, 24.2.2023, 2023/401 | 60 |

Page numbers in answers are PDF page numbers, which is what the extraction step sees. The printed
Official Journal page labels (for example `L 82/75`) differ.

## Limitations

- Fifty questions is a small sample, and they were written by the author of the code, not by a
  domain expert. Treat the rates as indicative, not as a benchmark.
- Keyword retrieval fails on paraphrases: a question that avoids the regulation's own vocabulary
  can retrieve the wrong page even when the answer is in the corpus.
- No reranker and fixed-size chunks. A question whose answer straddles a chunk boundary is weaker.
- The extractive fallback quotes sentences; it does not reason, summarise across pages or combine
  two requirements.
- The 0.5B generation model does not follow the citation instruction (0/50), and a 3B model did not
  fit on the machine used for measurement. Generated answers are therefore not trustworthy as
  citations, even though the citation array is.
- English only, single process, no authentication, no concurrency testing. It is a demo service,
  not a deployment.
- The corpus is six regulations. Questions outside them are supposed to return `NOT_IN_CONTEXT`;
  that behaviour is prompt-instructed, not verified by the evaluation set.

## What I took from it

- Page-safe chunking is the cheapest correctness win in the whole pipeline. Citations became exact
  the moment a chunk could no longer cross a page, and it cost nothing in retrieval quality.
- A small retrieval tweak beat a change of method. The phrase bonus lifted hit@4 from 80% to 85% on
  the earlier 20-question set, while swapping BM25 for embeddings moved it the other way (76%).
- Model size is a real constraint, not a detail. The pipeline works end to end with a 0.5B model,
  but instruction-following for citations needs a model this machine cannot hold, and that changed
  what the project can honestly claim.

Next, in order of expected value: a cross-encoder reranker over the top 20 chunks; a larger
question set with a second person writing half of it; a 7B-class model on a machine with real RAM
to test whether citation-following appears; and streaming responses so the API feels usable at
10 seconds per answer.

## Licence

MIT for the code, see [LICENSE](LICENSE). The regulation texts are UN/ECE texts republished in the
Official Journal of the European Union and are not covered by that licence.
