"""Small-sample statistics for judge comparisons (numpy only, deterministic seeds)."""

from typing import Dict, Sequence

import numpy as np

N_BOOT = 10_000
MIN_N_SIGNIFICANCE = 10  # below this a bootstrap CI collapses and says nothing about the population


def mean_ci(values: Sequence[float], seed: int = 0, level: float = 0.95) -> Dict[str, float]:
    """Mean with a percentile bootstrap confidence interval."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(N_BOOT, len(x)), replace=True).mean(axis=1)
    alpha = (1 - level) / 2
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "lo": float(np.quantile(boots, alpha)),
        "hi": float(np.quantile(boots, 1 - alpha)),
    }


def paired_diff_ci(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Dict[str, float]:
    """CI of mean(b - a) over paired samples; 'significant' when the interval excludes 0."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    out = mean_ci(diff, seed=seed)
    out["significant"] = bool(out["n"] >= MIN_N_SIGNIFICANCE and (out["lo"] > 0 or out["hi"] < 0))
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as in scipy.stats.rankdata."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")  # a constant metric carries no ranking information
    return float(np.corrcoef(rx, ry)[0, 1])


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Agreement between two pass/fail judgements, corrected for chance."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if len(a) == 0:
        return float("nan")
    observed = float((a == b).mean())
    expected = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)
