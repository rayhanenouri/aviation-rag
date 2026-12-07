# Hallucination experiments: DeepEval vs RAGAS

Measures hallucination in the aviation RAG assistant with two evaluation frameworks, validates the
judges before trusting them, and tests whether hybrid retrieval reduces hallucination.

## Questions

| # | Question | Experiment |
|---|---|---|
| E1 | Do the metrics actually catch a hallucination in aviation answers? | Inject one changed fact (AD number, date, number) into answers whose original fact is in the retrieved context, and check each metric scores the altered answer lower |
| E2 | Do DeepEval and RAGAS agree, and at what cost? | Score identical frozen answers with both; Spearman correlation, Cohen's kappa on pass/fail, judge error rate, latency |
| E3 | Does hybrid + rerank retrieval reduce hallucination vs dense? | Paired comparison on questions answered by both configs, 95% bootstrap CI; refusal rates reported separately |

## Metrics

| Name | Framework | Measures | Pass |
|---|---|---|---|
| `deepeval_faithfulness` | DeepEval | share of answer claims supported by the retrieved chunks | ≥ 0.7 |
| `deepeval_hallucination` | DeepEval | answer contradicts the reference answer (lower is better) | ≤ 0.3 |
| `ragas_faithfulness` | RAGAS | share of answer claims supported by the retrieved chunks | ≥ 0.7 |
| `ragas_groundedness` | RAGAS (NVIDIA metric) | answer grounded in the chunks, dual-judge 0 / 0.5 / 1 | ≥ 0.75 |
| `ragas_answer_correctness` | RAGAS | claim-level F1 against the ground truth (factuality only) | ≥ 0.5 |
| `ragas_answer_accuracy` | RAGAS (NVIDIA metric) | agreement with the ground truth, dual-judge 0 / 0.5 / 1 | ≥ 0.75 |

Faithfulness and correctness are reported separately on purpose: an answer can invent nothing and
still be incomplete (e.g. "the effective date is not stated" when it is).

## Method decisions

- **Frozen outputs (E0).** Answers are generated once per config and stored with the exact chunks
  the LLM saw (`data/frozen_*.jsonl`). Every metric scores identical inputs; reruns never call the
  generator; the generator's sampling noise (temperature 0.1) cannot leak into metric comparisons.
- **Judge independent from the generator.** Generator: gpt-oss-120b. Judge: qwen3.8-27b (Groq),
  temperature 0, JSON mode. Optional second judge: gemini-3.5-flash on a small subset
  (free tier ≈ 20 calls/day); **not yet verified to run** (requests timed out on 2026-12-07).
- **Separate eval environment.** RAGAS 0.4 needs `huggingface_hub` 2.x, which can break the app's
  pinned `sentence-transformers`. Generation runs in `.venv`, judging in `.venv-eval`
  (`requirements-eval.txt`). The previously pinned `ragas==0.2.10` did not import with the current
  LangChain and was never used.
- **Failures are not scores.** RAGAS returns NaN silently when a judge call fails; the runner stores
  that as an error and the error count is reported per metric.
- **`HallucinationMetric` gets the reference answer as `context`.** DeepEval defines `context` as
  ideal context; fed the retrieved chunks, it counted irrelevant chunks as contradictions
  (a correct answer scored 0.6 in a smoke test). Consequence: it only detects contradictions with
  facts present in the reference.
- **Statistics.** 95% percentile bootstrap (10,000 resamples, fixed seed); a difference is called
  significant only if the paired CI excludes 0 **and** n ≥ 10.
- **Refusals.** Hallucination metrics are computed on answered questions only (a refusal has no
  claims). Because refusing more trivially lowers hallucination, coverage is always reported next to
  them, and correctness is also reported end to end with refusals scored 0.

## Run

```bash
python3.12 -m venv .venv-eval && .venv-eval/bin/pip install -r requirements-eval.txt

make eval-freeze        # E0: .venv, ~92 generator calls (2 configs x 46 questions), resumable
make eval-perturb       # E1 dataset, deterministic (seed 13, 20 pairs)
make eval-judge         # E1-E3 scoring, .venv-eval, cached in results/scores.jsonl, resumable
make eval-analyze       # results/summary.md, summary.json, disagreements.md
```

Free-tier limits may stop a scoring run; rerun the same command and it resumes from the cache.

## Known limitations

- 40 in-scope questions, ~30 answered per config: wide confidence intervals; small effects will not
  reach significance.
- One judge model for the full run; the second-judge agreement covers a small subset at most.
- Injected hallucinations are single-fact substitutions; they do not cover fabricated procedures or
  unsupported reasoning.
