"""Shared paths, metric registry metadata and JSONL helpers for the hallucination experiments.

Kept free of heavy imports so it can be used from both environments (app and eval) and from tests.
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results"
EVAL_DATASET = REPO_ROOT / "eval_dataset.json"

CONFIGS = ("dense", "hybrid_rerank")
TOP_K = 5  # same number of chunks the pipeline sends to the generator

# name -> (framework, what it measures, higher_is_better, pass threshold on the reported scale)
METRICS: Dict[str, tuple] = {
    "deepeval_faithfulness": ("DeepEval", "claims supported by context", True, 0.7),
    "deepeval_hallucination": ("DeepEval", "answer contradicts reference answer", False, 0.3),
    "ragas_faithfulness": ("RAGAS", "claims supported by context", True, 0.7),
    "ragas_groundedness": ("RAGAS (NVIDIA)", "answer grounded in context, 0/0.5/1", True, 0.75),
    "ragas_answer_correctness": ("RAGAS", "claim-level F1 vs ground truth", True, 0.5),
    "ragas_answer_accuracy": ("RAGAS (NVIDIA)", "agreement with ground truth, 0/0.5/1", True, 0.75),
}
HALLUCINATION_METRICS = (
    "deepeval_faithfulness",
    "deepeval_hallucination",
    "ragas_faithfulness",
    "ragas_groundedness",
)
CORRECTNESS_METRICS = ("ragas_answer_correctness", "ragas_answer_accuracy")


def groundedness_scale(metric: str, score: float) -> float:
    """Map every hallucination metric onto 'higher = more grounded' so they can be compared."""
    return score if METRICS[metric][2] else 1.0 - score


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
