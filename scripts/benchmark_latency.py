"""Measure retrieval and end-to-end answer latency on in-scope evaluation questions.

Writes benchmarks/latency.json. The first query is a warm-up (model loading) and is excluded.
Usage: python scripts/benchmark_latency.py [--n 15]
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from src.rag_pipeline import AviationRAG
from src.vector_store import AviationVectorStore

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=15)
    args = parser.parse_args()

    questions = [
        q["question"] for q in json.loads((ROOT / "eval_dataset.json").read_text()) if q["in_scope"]
    ]
    vs = AviationVectorStore(persist_dir=str(ROOT / "data" / "chroma_db"))
    vs.load_existing()
    rag = AviationRAG(vs)
    rag.query(questions[0])  # warm-up: loads the cross-encoder

    retrieval_ms, total_s = [], []
    for q in questions[1 : args.n + 1]:
        start = time.perf_counter()
        rag.retriever.retrieve(q, k=5)
        retrieval_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        rag.query(q)
        total_s.append(time.perf_counter() - start)
        time.sleep(2)  # stay under the generator's free-tier rate limit

    result = {
        "questions": len(total_s),
        "retrieval_ms": {
            "median": round(statistics.median(retrieval_ms)),
            "p90": round(percentile(retrieval_ms, 0.9)),
        },
        "end_to_end_s": {
            "median": round(statistics.median(total_s), 2),
            "p90": round(percentile(total_s, 0.9), 2),
        },
        "setup": f"CPU only ({platform.processor() or platform.machine()}), hybrid + Cross-Encoder rerank, Groq gpt-oss-120b",
    }
    out = ROOT / "benchmarks" / "latency.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
