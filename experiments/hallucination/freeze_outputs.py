"""E0: generate answers once per retrieval config and freeze them with the exact chunks the LLM saw.

Runs in the app environment (.venv). Judging later reads only these files, so every metric and
framework scores identical inputs and results are reproducible without calling the generator again.
Resumable: ids already in the output file are skipped (useful under free-tier rate limits).

Usage: python -m experiments.hallucination.freeze_outputs [--configs dense hybrid_rerank] [--limit N]
"""

import argparse
import json
import time

from experiments.hallucination.common import (
    CONFIGS,
    DATA_DIR,
    EVAL_DATASET,
    TOP_K,
    append_jsonl,
    git_sha,
    now,
    read_jsonl,
)

MAX_RETRIES = 5


class DenseRetriever:
    """Baseline: embeddings only, same interface as HybridRetriever.retrieve."""

    def __init__(self, vector_store):
        self.vector_store = vector_store

    def retrieve(self, question, k=TOP_K, metadata_filter=None):
        return self.vector_store.similarity_search_with_score(
            query=question, k=k, filter=metadata_filter
        )


class RecordingRetriever:
    """Wraps a retriever and keeps the last result, so we store exactly what the LLM received."""

    def __init__(self, inner):
        self.inner = inner
        self.last = []

    def retrieve(self, question, k=TOP_K, metadata_filter=None):
        self.last = self.inner.retrieve(question, k=k, metadata_filter=metadata_filter)
        return self.last


def query_with_retry(rag, question):
    for attempt in range(MAX_RETRIES):
        try:
            return rag.query(question)
        except Exception as error:  # groq rate limits surface as provider-specific exceptions
            if "rate" not in str(error).lower() or attempt == MAX_RETRIES - 1:
                raise
            wait = 15 * (attempt + 1)
            print(f"    rate limited, retrying in {wait}s")
            time.sleep(wait)


def freeze(config: str, limit: int = None, pause: float = 3.0) -> None:
    from src.evaluate import is_refusal
    from src.rag_pipeline import AviationRAG
    from src.vector_store import AviationVectorStore

    vs = AviationVectorStore()
    vs.load_existing()
    rag = AviationRAG(vs)
    inner = DenseRetriever(vs) if config == "dense" else rag.retriever
    rag.retriever = RecordingRetriever(inner)

    out = DATA_DIR / f"frozen_{config}.jsonl"
    done = {row["id"] for row in read_jsonl(out)}
    with open(EVAL_DATASET) as f:
        dataset = json.load(f)
    sha = git_sha()

    for i, item in enumerate(dataset[:limit] if limit else dataset):
        sample_id = f"q{i:03d}"
        if sample_id in done:
            continue
        print(f"[{config}] {sample_id} {item['question'][:70]}")
        answer = query_with_retry(rag, item["question"])["answer"]
        row = {
            "id": sample_id,
            "config": config,
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "in_scope": item["in_scope"],
            "expected_file": item.get("expected_file"),
            "expected_page": item.get("expected_page"),
            "answer": answer,
            "refused": is_refusal(answer),
            "contexts": [
                {
                    "source_file": doc.metadata["source_file"],
                    "page": doc.metadata["page_number"],
                    "retrieval_score": round(float(score), 4),
                    "text": doc.page_content,
                }
                for doc, score in rag.retriever.last
            ],
            "generator": "groq/openai/gpt-oss-120b (temperature 0.1)",
            "git_sha": sha,
            "created_at": now(),
        }
        append_jsonl(out, [row])
        time.sleep(pause)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke runs)")
    args = parser.parse_args()
    for config in args.configs:
        freeze(config, args.limit)


if __name__ == "__main__":
    main()
