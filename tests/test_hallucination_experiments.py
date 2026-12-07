"""Unit tests for the deterministic parts of the hallucination experiments (no LLM calls)."""

import math

from experiments.hallucination.common import groundedness_scale
from experiments.hallucination.perturb import normalize, perturb_answer
from experiments.hallucination.stats import cohen_kappa, mean_ci, paired_diff_ci, spearman

CONTEXT = "EASA AD No.: 2024-0038 Issued: 05 February 2024 Effective Date: 19 February 2024. Interval 600 FH."


def test_normalize_unifies_generator_hyphens_and_spaces():
    assert normalize("AD 2024‑0038 on 5 February") == "AD 2024-0038 on 5 February"


def test_ad_number_is_changed_first_when_supported_by_context():
    perturbed, edit = perturb_answer("EASA AD 2024‑0038 applies to the A320.", CONTEXT)
    assert edit == {"kind": "ad_number", "original": "2024-0038", "perturbed": "2024-0045"}
    assert "2024-0045" in perturbed and "2024-0038" not in perturbed


def test_date_matches_context_with_leading_zero():
    perturbed, edit = perturb_answer("It was issued on 5 February 2024.", CONTEXT)
    assert edit["kind"] == "date" and edit["original"] == "5 February 2024"
    assert edit["perturbed"] not in CONTEXT


def test_number_must_be_supported_by_context():
    assert perturb_answer("The interval is 750 FH.", CONTEXT) is None
    perturbed, edit = perturb_answer("The interval is 600 FH.", CONTEXT)
    assert edit == {"kind": "number", "original": "600", "perturbed": "780"}


def test_substitute_value_already_in_context_is_rejected():
    # 12 -> 16, but 16 is also in the context: the altered claim could still be supported
    context = "Repeat every 12 months. Applies to 16 aircraft. Interval 600 FH."
    perturbed, edit = perturb_answer("Repeat every 12 months, interval 600 FH.", context)
    assert edit["original"] == "600"  # skipped 12 and moved on to the next supported fact
    assert perturb_answer("Repeat every 12 months.", context) is None


def test_no_supported_fact_means_no_pair():
    assert perturb_answer("Inspect the fan blades.", CONTEXT) is None


def test_groundedness_scale_flips_lower_is_better_metrics():
    assert groundedness_scale("deepeval_hallucination", 0.25) == 0.75
    assert groundedness_scale("ragas_faithfulness", 0.25) == 0.25


def test_mean_ci_contains_mean_and_is_deterministic():
    ci = mean_ci([0.2, 0.4, 0.6, 0.8, 1.0])
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
    assert ci == mean_ci([0.2, 0.4, 0.6, 0.8, 1.0])


def test_paired_diff_detects_consistent_improvement_only():
    assert paired_diff_ci([0.1, 0.2, 0.3, 0.4] * 3, [0.6, 0.7, 0.8, 0.9] * 3)["significant"]
    assert not paired_diff_ci([0.1, 0.9, 0.2, 0.8] * 3, [0.9, 0.1, 0.8, 0.2] * 3)["significant"]


def test_no_significance_claim_on_tiny_samples():
    # n=1 gives a zero-width bootstrap interval; that must never be reported as significant
    assert not paired_diff_ci([0.5], [0.75])["significant"]


def test_spearman_handles_ties_and_constant_input():
    assert math.isclose(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(spearman([1, 1, 2, 3], [1, 1, 2, 3]), 1.0)
    assert math.isnan(spearman([1, 1, 1, 1], [1, 2, 3, 4]))


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_daily_quota_stops_the_run_instead_of_recording_errors(monkeypatch):
    import pytest

    from experiments.hallucination import score

    class QuotaScorer:
        calls = 0

        def score(self, metric, sample):
            self.calls += 1
            raise RuntimeError("Error code: 429 - Rate limit reached on tokens per day (TPD)")

    scorer = QuotaScorer()
    monkeypatch.setattr(score.time, "sleep", lambda s: None)
    with pytest.raises(score.DailyQuotaExhausted):
        score.score_with_retry(scorer, "ragas_faithfulness", {})
    assert scorer.calls == 1  # no retries burned on a limit that resets tomorrow


def test_per_minute_rate_limit_is_retried(monkeypatch):
    from experiments.hallucination import score

    class FlakyScorer:
        calls = 0

        def score(self, metric, sample):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Error code: 429 - Rate limit reached on tokens per minute")
            return 0.8

    monkeypatch.setattr(score.time, "sleep", lambda s: None)
    assert score.score_with_retry(FlakyScorer(), "ragas_faithfulness", {}) == (0.8, None)
