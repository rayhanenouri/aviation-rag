import json
import os
import sys
import time

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from google import genai
from pydantic import BaseModel

from src.rag_pipeline import AviationRAG
from src.vector_store import AviationVectorStore

REFUSAL_PHRASE = "don't have that information"
FAITHFULNESS_PASS = 0.7  # stricter, an unsupported claim in maintenance data is a safety issue
RELEVANCY_PASS = 0.5
PAUSE_SECONDS = 2  # stay under the gemini free-tier rate limit
TOP_K = 5  # same number of chunks the pipeline sends to the llm


class GeminiJudge(DeepEvalBaseLLM):
    """Gemini as external judge, a different model family from the groq generator."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found, it is needed for evaluation.")
        self.client = genai.Client(api_key=api_key)

    def load_model(self):
        return self.client

    def generate(self, prompt: str, schema: BaseModel = None) -> str:
        interaction = self.client.interactions.create(model="gemini-3.5-flash", input=prompt)
        return interaction.output_text

    async def a_generate(self, prompt: str, schema: BaseModel = None) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return "gemini-3.5-flash"


def is_refusal(answer: str) -> bool:
    # normalize curly apostrophes so the check does not miss a real refusal
    return REFUSAL_PHRASE in answer.lower().replace("\u2019", "'")


def safe_score(metric, test_case):
    """Score one metric, return None if the judge call fails so one error does not stop the run."""
    try:
        metric.measure(test_case)
        return metric.score
    except Exception as error:
        print(f"    judge error in {metric.__class__.__name__}: {error}")
        return None


def summarize(scores, threshold):
    valid = [s for s in scores if s is not None]
    if not valid:
        return {"mean": None, "passed": 0, "scored": 0}
    return {
        "mean": round(sum(valid) / len(valid), 3),
        "passed": sum(1 for s in valid if s >= threshold),
        "scored": len(valid),
    }


def run_evaluation(use_judge: bool = True):
    with open("eval_dataset.json") as f:
        dataset = json.load(f)

    vs = AviationVectorStore()
    vs.load_existing()
    rag = AviationRAG(vs)

    # gemini free tier allows ~20 calls a day, so refusal checks can run without the judge
    if use_judge:
        judge = GeminiJudge()
        faithfulness = FaithfulnessMetric(model=judge, threshold=FAITHFULNESS_PASS)
        relevancy = AnswerRelevancyMetric(model=judge, threshold=RELEVANCY_PASS)

    rows = []
    for i, item in enumerate(dataset, 1):
        question = item["question"]
        print(f"[{i}/{len(dataset)}] {question[:70]}")

        answer = rag.query(question)["answer"]
        refused = is_refusal(answer)
        row = {
            "question": question,
            "in_scope": item["in_scope"],
            "refused": refused,
            "answer": answer,
            "faithfulness": None,
            "relevancy": None,
        }

        # a refusal has no claims to check, scoring it would inflate faithfulness
        if use_judge and item["in_scope"] and not refused:
            # judge must see the full chunks the llm saw, the pipeline only returns 300-char previews
            chunks = rag.retriever.retrieve(question, k=TOP_K)
            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=item["ground_truth"],
                retrieval_context=[doc.page_content for doc, _ in chunks],
            )
            row["faithfulness"] = safe_score(faithfulness, test_case)
            row["relevancy"] = safe_score(relevancy, test_case)
            print(f"    faithfulness {row['faithfulness']}  relevancy {row['relevancy']}")
            time.sleep(PAUSE_SECONDS)
        else:
            print(f"    refused: {refused}")

        rows.append(row)

    in_scope = [r for r in rows if r["in_scope"]]
    out_of_scope = [r for r in rows if not r["in_scope"]]
    answered = [r for r in in_scope if not r["refused"]]

    faith = summarize([r["faithfulness"] for r in answered], FAITHFULNESS_PASS)
    relev = summarize([r["relevancy"] for r in answered], RELEVANCY_PASS)
    correct_refusals = sum(r["refused"] for r in out_of_scope)
    false_refusals = sum(r["refused"] for r in in_scope)

    print("\nEvaluation report")
    print(
        f"Questions             : {len(rows)} ({len(in_scope)} in-scope, {len(out_of_scope)} out-of-scope)"
    )
    print(f"Generator / judge     : groq gpt-oss-120b / gemini-3.5-flash")
    print(
        f"Faithfulness          : mean {faith['mean']}, {faith['passed']}/{faith['scored']} at >= {FAITHFULNESS_PASS}"
    )
    print(
        f"Answer relevancy      : mean {relev['mean']}, {relev['passed']}/{relev['scored']} at >= {RELEVANCY_PASS}"
    )
    print(f"Out-of-scope refused  : {correct_refusals}/{len(out_of_scope)}")
    print(f"In-scope wrongly refused: {false_refusals}/{len(in_scope)}")

    report = {
        "questions": len(rows),
        "llm_generation": "groq/gpt-oss-120b",
        "llm_judge": "gemini-3.5-flash",
        "faithfulness": faith,
        "answer_relevancy": relev,
        "out_of_scope_refused": f"{correct_refusals}/{len(out_of_scope)}",
        "in_scope_wrongly_refused": f"{false_refusals}/{len(in_scope)}",
        "per_question": rows,
    }
    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nsaved evaluation_report.json")


if __name__ == "__main__":
    run_evaluation(use_judge="--no-judge" not in sys.argv)
