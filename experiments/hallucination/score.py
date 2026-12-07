"""Score frozen samples with DeepEval and RAGAS metrics (eval environment).

Every result is appended to results/scores.jsonl keyed by (dataset, sample id, metric, judge), so
interrupted runs resume where they stopped and no judge call is ever paid twice. A metric that
returns NaN (RAGAS does this silently when the judge call fails) is stored as an error, never as a score.

Usage:
  python -m experiments.hallucination.score --dataset hybrid_rerank
  python -m experiments.hallucination.score --dataset perturbed --metrics deepeval_faithfulness ragas_faithfulness
  python -m experiments.hallucination.score --dataset hybrid_rerank --judge gemini-3.5-flash \
      --metrics deepeval_faithfulness --limit 6
"""

import argparse
import asyncio
import math
import sys
import time
import warnings

from dotenv import load_dotenv

from experiments.hallucination.common import (
    DATA_DIR,
    HALLUCINATION_METRICS,
    METRICS,
    REPO_ROOT,
    RESULTS_DIR,
    append_jsonl,
    now,
    read_jsonl,
)
from experiments.hallucination.judges import DEFAULT_JUDGE, JUDGES, deepeval_judge, ragas_judge

SCORES = RESULTS_DIR / "scores.jsonl"
DATASETS = {
    "dense": "frozen_dense.jsonl",
    "hybrid_rerank": "frozen_hybrid_rerank.jsonl",
    "perturbed": "perturbed.jsonl",
}
MAX_RETRIES = 6
# rate limits and network hiccups are retried; anything else (bad JSON, schema errors) is recorded
TRANSIENT = ("429", "rate", "disconnected", "timeout", "timed out", "503", "502", "connection")
# a daily quota does not recover within the retry window: stop and resume after the reset
DAILY_QUOTA = ("tokens per day", "(tpd)", "requests per day", "(rpd)")
EXIT_DAILY_QUOTA = 75  # EX_TEMPFAIL: rerun the same command later, finished scores are kept


class DailyQuotaExhausted(RuntimeError):
    """The judge provider's daily limit is reached; further calls would only record errors."""


def load_samples(dataset: str):
    rows = read_jsonl(DATA_DIR / DATASETS[dataset])
    if dataset == "perturbed":
        return rows
    # a refusal has no claims to check, and out-of-scope questions have no reference answer
    return [r for r in rows if r["in_scope"] and not r["refused"]]


class Scorer:
    def __init__(self, judge: str):
        self.judge = judge
        self._deepeval = None
        self._ragas = None
        # one loop for the whole run: the async HTTP client is bound to the loop it was first used on,
        # so a fresh asyncio.run() per call fails with "Event loop is closed"
        self._loop = asyncio.new_event_loop()

    def deepeval_model(self):
        if self._deepeval is None:
            self._deepeval = deepeval_judge(self.judge)
        return self._deepeval

    def ragas_llm(self):
        if self._ragas is None:
            self._ragas = ragas_judge(self.judge)
        return self._ragas

    def score(self, metric: str, sample: dict) -> float:
        contexts = [c["text"] for c in sample["contexts"]]
        q, a, ref = sample["question"], sample["answer"], sample["ground_truth"]

        if metric.startswith("deepeval_"):
            from deepeval.metrics import FaithfulnessMetric, HallucinationMetric
            from deepeval.test_case import LLMTestCase

            # HallucinationMetric's `context` is the *ideal* context (DeepEval docs), not the retrieved
            # chunks: fed retrieved chunks it counts every irrelevant chunk as a contradiction. We pass
            # the reference answer, making it a reference-based contradiction check.
            case = LLMTestCase(input=q, actual_output=a, retrieval_context=contexts, context=[ref])
            cls = FaithfulnessMetric if metric == "deepeval_faithfulness" else HallucinationMetric
            m = cls(model=self.deepeval_model(), include_reason=False, async_mode=False)
            m.measure(case)
            return m.score

        from ragas.metrics.collections import (
            AnswerAccuracy,
            AnswerCorrectness,
            Faithfulness,
            ResponseGroundedness,
        )

        llm = self.ragas_llm()
        if metric == "ragas_faithfulness":
            coro = Faithfulness(llm=llm).ascore(
                user_input=q, response=a, retrieved_contexts=contexts
            )
        elif metric == "ragas_groundedness":
            coro = ResponseGroundedness(llm=llm).ascore(response=a, retrieved_contexts=contexts)
        elif metric == "ragas_answer_correctness":
            # factuality only (weight 0 on embedding similarity): claim-level F1 against ground truth
            coro = AnswerCorrectness(llm=llm, weights=[1.0, 0.0]).ascore(
                user_input=q, response=a, reference=ref
            )
        elif metric == "ragas_answer_accuracy":
            coro = AnswerAccuracy(llm=llm).ascore(user_input=q, response=a, reference=ref)
        else:
            raise ValueError(f"unknown metric {metric}")
        return self._loop.run_until_complete(coro).value


def score_with_retry(scorer: Scorer, metric: str, sample: dict):
    for attempt in range(MAX_RETRIES):
        try:
            value = scorer.score(metric, sample)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                raise RuntimeError("metric returned NaN (judge call failed silently)")
            return float(value), None
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            if any(s in text.lower() for s in DAILY_QUOTA):
                raise DailyQuotaExhausted(text[:200]) from error
            if any(s in text.lower() for s in TRANSIENT) and attempt < MAX_RETRIES - 1:
                wait = 20 * (attempt + 1)
                print(f"    transient error ({text[:60]}), retrying in {wait}s")
                time.sleep(wait)
                continue
            return None, text[:300]


def run(dataset: str, metrics, judge: str, limit: int = None, pause: float = 1.0) -> None:
    done = {
        (r["dataset"], r["id"], r["metric"], r["judge"])
        for r in read_jsonl(SCORES)
        if r["score"] is not None
    }
    samples = load_samples(dataset)[:limit] if limit else load_samples(dataset)
    scorer = Scorer(judge)
    for sample in samples:
        for metric in metrics:
            if (dataset, sample["id"], metric, judge) in done:
                continue
            start = time.time()
            value, error = score_with_retry(scorer, metric, sample)
            append_jsonl(
                SCORES,
                [
                    {
                        "dataset": dataset,
                        "id": sample["id"],
                        "metric": metric,
                        "judge": judge,
                        "score": value,
                        "error": error,
                        "seconds": round(time.time() - start, 1),
                        "scored_at": now(),
                    }
                ],
            )
            shown = f"{value:.3f}" if value is not None else f"ERROR {error[:80]}"
            print(f"[{dataset}] {sample['id']} {metric:26s} {shown}")
            time.sleep(pause)


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--metrics", nargs="+", choices=METRICS)
    parser.add_argument("--judge", choices=JUDGES, default=DEFAULT_JUDGE)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    default = HALLUCINATION_METRICS if args.dataset == "perturbed" else tuple(METRICS)
    try:
        run(args.dataset, args.metrics or default, args.judge, args.limit)
    except DailyQuotaExhausted as error:
        print(f"daily judge quota reached, stopping ({error}). Rerun later to resume.")
        sys.exit(EXIT_DAILY_QUOTA)


if __name__ == "__main__":
    main()
