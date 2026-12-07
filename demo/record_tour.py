"""Run the guided tour once against the real pipeline and save every output for the static demo.

Needs GROQ_API_KEY and the index (python ingest.py). Writes demo/site/tour.json, which
demo/build_site.py renders into the GitHub Pages demo. Nothing in the JSON is edited by hand:
re-run this script to refresh it.

Usage: python -m demo.record_tour
"""

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from demo.tour import TOUR
from src.rag_pipeline import AviationRAG
from src.vector_store import AviationVectorStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "site" / "tour.json"
SNIPPET_CHARS = 280


def hit(doc, rank: int, expected: dict) -> dict:
    meta = doc.metadata
    return {
        "rank": rank,
        "file": meta["source_file"],
        "page": meta["page_number"],
        "expected": meta["source_file"] == expected.get("expected_file")
        and meta["page_number"] == expected.get("expected_page"),
    }


def main() -> None:
    references = {q["question"]: q for q in json.loads((ROOT / "eval_dataset.json").read_text())}
    vs = AviationVectorStore(persist_dir=str(ROOT / "data" / "chroma_db"))
    vs.load_existing()
    rag = AviationRAG(vs)
    rag.query(TOUR[0]["question"])  # warm-up: loads the cross-encoder, excluded from timings

    steps = []
    for step in TOUR:
        question, ref = step["question"], references.get(step["question"], {})
        dense = vs.similarity_search_with_score(question, k=5)
        hybrid = rag.retriever.retrieve(question, k=5)
        start = time.perf_counter()
        result = rag.query(question)
        seconds = time.perf_counter() - start
        steps.append(
            {
                **step,
                "answer": result["answer"],
                "seconds": round(seconds, 2),
                "sources": [
                    {
                        "file": s["file"],
                        "page": s["page"],
                        "relevance": round(s["similarity_score"]),
                        "snippet": " ".join(s["content"].split())[:SNIPPET_CHARS],
                    }
                    for s in result["sources"]
                ],
                "dense": [hit(doc, i, ref) for i, (doc, _) in enumerate(dense, 1)],
                "hybrid": [hit(doc, i, ref) for i, (doc, _) in enumerate(hybrid, 1)],
                "reference": ref.get("ground_truth"),
                "in_scope": ref.get("in_scope", True),
            }
        )
        print(f"{step['title']}: {seconds:.1f} s")
        time.sleep(2)  # free-tier rate limit

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "git_sha": sha,
                "generator": "gpt-oss-120b on Groq, temperature 0.1",
                "retrieval": "BM25 + all-MiniLM-L6-v2, reciprocal rank fusion, "
                "ms-marco-MiniLM-L-6-v2 reranker",
                "hardware": f"CPU ({platform.machine()})",
                "steps": steps,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
