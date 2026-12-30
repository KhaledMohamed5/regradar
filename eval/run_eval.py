"""Measures the retriever and the citations on the 20 hand-made questions.

    python eval/run_eval.py --k 4

Two numbers come out:
  hit@k     the expected page is among the k retrieved chunks
  cited     the answer itself names the expected page, like (R157 p.6)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, corpus, generator, retriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--backend", choices=["auto", "lexical", "ollama"], default="auto")
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    args = parser.parse_args()

    chunks = corpus.load_chunks()
    vectors = corpus.load_vectors()
    backend = args.backend
    if backend == "auto":
        backend = "ollama" if (vectors is not None and retriever.ollama_is_up()) else "lexical"
    engine = retriever.Dense(chunks, vectors) if backend == "ollama" else retriever.BM25(chunks)

    questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines() if line.strip()]

    rows, hit1, hitk, reciprocal, cited = [], 0, 0, 0.0, 0
    print(f"backend={backend}  k={args.k}  questions={len(questions)}")
    print(f"{'id':<5}{'expected':<12}{'top-1':<12}{'hit@k':<7}{'cited':<7}question")
    for item in questions:
        started = time.perf_counter()
        if backend == "ollama":
            hits = engine.search(retriever.embed_text(item["question"]), k=args.k)
            answer = generator.generate_with_ollama(item["question"], hits)
        else:
            hits = engine.search(item["question"], k=args.k)
            answer = generator.extractive_answer(item["question"], hits)
        latency_ms = (time.perf_counter() - started) * 1000

        expected = (item["doc"], int(item["page"]))
        top = (hits[0][0].doc, hits[0][0].page) if hits else None
        rank = next((i + 1 for i, (chunk, _s) in enumerate(hits) if (chunk.doc, chunk.page) == expected), None)

        hit1 += int(rank == 1)
        hitk += int(rank is not None)
        reciprocal += 1.0 / rank if rank else 0.0
        marker = f"({expected[0]} p.{expected[1]})"
        was_cited = marker in answer
        cited += int(was_cited)

        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected": f"{expected[0]} p.{expected[1]}",
                "top1": f"{top[0]} p.{top[1]}" if top else "-",
                "rank": rank,
                "cited": was_cited,
                "latency_ms": round(latency_ms, 1),
                "answer": answer,
            }
        )
        print(
            f"{item['id']:<5}{expected[0] + ' p.' + str(expected[1]):<12}"
            f"{(top[0] + ' p.' + str(top[1])) if top else '-':<12}"
            f"{'yes' if rank else 'no':<7}{'yes' if was_cited else 'no':<7}{item['question'][:60]}"
        )

    latencies = sorted(row["latency_ms"] for row in rows)
    total = len(questions)
    summary = {
        "backend": backend,
        "k": args.k,
        "questions": total,
        "hit_at_1": f"{hit1}/{total}",
        "hit_at_k": f"{hitk}/{total}",
        "mrr": round(reciprocal / total, 3),
        "citation_accuracy": f"{cited}/{total}",
        "hit_at_1_pct": round(100 * hit1 / total, 1),
        "hit_at_k_pct": round(100 * hitk / total, 1),
        "citation_accuracy_pct": round(100 * cited / total, 1),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "latency_p95_ms": round(latencies[max(0, int(len(latencies) * 0.95) - 1)], 1) if latencies else None,
        "llm_model": config.LLM_MODEL if backend == "ollama" else None,
        "embed_model": config.EMBED_MODEL if backend == "ollama" else None,
    }
    print()
    print(
        f"hit@1 {hit1}/{total} ({summary['hit_at_1_pct']}%)   "
        f"hit@{args.k} {hitk}/{total} ({summary['hit_at_k_pct']}%)   "
        f"citation accuracy {cited}/{total} ({summary['citation_accuracy_pct']}%)   "
        f"MRR {summary['mrr']}   latency p50 {summary['latency_p50_ms']} ms / p95 {summary['latency_p95_ms']} ms"
    )
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
