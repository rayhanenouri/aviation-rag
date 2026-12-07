"""Turn results/scores.jsonl into results/summary.{md,json} and results/disagreements.md.

E1  judge validation on injected hallucinations (does each metric catch a changed fact?)
E2  DeepEval vs RAGAS on identical frozen answers (correlation, pass/fail agreement, reliability, cost)
E3  dense vs hybrid + rerank (paired difference with bootstrap CI; refusals reported separately)

Usage: python -m experiments.hallucination.analyze [--judge qwen3.8-27b]
"""

import argparse
import itertools
import json
from collections import defaultdict
from statistics import mean

from experiments.hallucination.common import (
    CORRECTNESS_METRICS,
    DATA_DIR,
    HALLUCINATION_METRICS,
    METRICS,
    RESULTS_DIR,
    groundedness_scale,
    read_jsonl,
)
from experiments.hallucination.stats import cohen_kappa, mean_ci, paired_diff_ci, spearman

DEFAULT_JUDGE = "qwen3.8-27b"


def pass_threshold(metric: str) -> float:
    """Threshold on the 'higher = more grounded' scale."""
    _, _, higher_is_better, threshold = METRICS[metric]
    return threshold if higher_is_better else 1.0 - threshold


def load_scores(judge: str):
    """{dataset: {metric: {id: score}}} for one judge, latest successful score wins; plus error counts."""
    scores = defaultdict(lambda: defaultdict(dict))
    errors = defaultdict(int)
    seconds = defaultdict(list)
    for r in read_jsonl(RESULTS_DIR / "scores.jsonl"):
        if r["judge"] != judge:
            continue
        if r["score"] is None:
            errors[(r["dataset"], r["metric"])] += 1
            continue
        scores[r["dataset"]][r["metric"]][r["id"]] = r["score"]
        seconds[r["metric"]].append(r["seconds"])
    return scores, errors, seconds


def fmt_ci(ci) -> str:
    return (
        "n/a"
        if ci["n"] == 0
        else f"{ci['mean']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] (n={ci['n']})"
    )


def e1_validation(scores):
    rows = []
    pert = scores.get("perturbed", {})
    for metric in HALLUCINATION_METRICS:
        s = pert.get(metric, {})
        pairs = sorted({k.rsplit("_", 1)[0] for k in s})
        pairs = [p for p in pairs if f"{p}_orig" in s and f"{p}_pert" in s]
        if not pairs:
            continue
        g = lambda key: groundedness_scale(metric, s[key])  # noqa: E731
        orig = [g(f"{p}_orig") for p in pairs]
        hall = [g(f"{p}_pert") for p in pairs]
        t = pass_threshold(metric)
        rows.append(
            {
                "metric": metric,
                "pairs": len(pairs),
                "hallucination_caught": sum(h < t for h in hall) / len(pairs),
                "original_flagged": sum(o < t for o in orig) / len(pairs),
                "score_dropped": sum(h < o for h, o in zip(hall, orig)) / len(pairs),
                "score_inverted": sum(h > o for h, o in zip(hall, orig)) / len(pairs),
                "mean_drop": mean_ci([o - h for o, h in zip(orig, hall)]),
            }
        )
    return rows


def e2_comparison(scores, errors, seconds, dataset="hybrid_rerank"):
    ds = scores.get(dataset, {})
    per_metric = []
    for metric in METRICS:
        s = ds.get(metric, {})
        if not s and not errors.get((dataset, metric)):
            continue
        values = [
            groundedness_scale(metric, v) if metric in HALLUCINATION_METRICS else v
            for v in s.values()
        ]
        per_metric.append(
            {
                "metric": metric,
                "framework": METRICS[metric][0],
                "measures": METRICS[metric][1],
                "mean": mean_ci(values),
                "errors": errors.get((dataset, metric), 0),
                "median_seconds": (
                    sorted(seconds[metric])[len(seconds[metric]) // 2] if seconds[metric] else None
                ),
            }
        )
    pairs = []
    for a, b in itertools.combinations(HALLUCINATION_METRICS, 2):
        common = sorted(set(ds.get(a, {})) & set(ds.get(b, {})))
        if len(common) < 3:
            continue
        xa = [groundedness_scale(a, ds[a][i]) for i in common]
        xb = [groundedness_scale(b, ds[b][i]) for i in common]
        pairs.append(
            {
                "a": a,
                "b": b,
                "n": len(common),
                "spearman": spearman(xa, xb),
                "kappa": cohen_kappa(
                    [x >= pass_threshold(a) for x in xa], [x >= pass_threshold(b) for x in xb]
                ),
            }
        )
    return per_metric, pairs


def e3_ablation(scores):
    frozen = {
        c: {r["id"]: r for r in read_jsonl(DATA_DIR / f"frozen_{c}.jsonl")}
        for c in ("dense", "hybrid_rerank")
    }
    coverage = {}
    for config, rows in frozen.items():
        in_scope = [r for r in rows.values() if r["in_scope"]]
        out_scope = [r for r in rows.values() if not r["in_scope"]]
        coverage[config] = {
            "in_scope_answered": sum(not r["refused"] for r in in_scope),
            "in_scope": len(in_scope),
            "out_of_scope_refused": sum(r["refused"] for r in out_scope),
            "out_of_scope": len(out_scope),
        }
    rows = []
    for metric in METRICS:
        d, h = scores.get("dense", {}).get(metric, {}), scores.get("hybrid_rerank", {}).get(
            metric, {}
        )
        common = sorted(set(d) & set(h))
        if not common:
            continue
        conv = (
            (lambda v: groundedness_scale(metric, v))
            if metric in HALLUCINATION_METRICS
            else (lambda v: v)
        )
        a, b = [conv(d[i]) for i in common], [conv(h[i]) for i in common]
        row = {
            "metric": metric,
            "paired_n": len(common),
            "dense": mean(a),
            "hybrid": mean(b),
            "diff": paired_diff_ci(a, b),
        }
        if metric in CORRECTNESS_METRICS:
            # end-to-end view: a refused in-scope question earns 0 correctness
            ids = [
                i
                for i, r in frozen["dense"].items()
                if r["in_scope"] and i in frozen["hybrid_rerank"]
            ]
            e2e = {}
            for config, s in (("dense", d), ("hybrid", h)):
                key = "hybrid_rerank" if config == "hybrid" else "dense"
                vals = [
                    0.0 if frozen[key][i]["refused"] else s[i]
                    for i in ids
                    if frozen[key][i]["refused"] or i in s
                ]
                e2e[config] = mean_ci(vals)
            row["end_to_end"] = e2e
        rows.append(row)
    return coverage, rows


def inter_judge(judge_a: str, judge_b: str):
    sa, _, _ = load_scores(judge_a)
    sb, _, _ = load_scores(judge_b)
    out = []
    for metric in METRICS:
        a, b = sa.get("hybrid_rerank", {}).get(metric, {}), sb.get("hybrid_rerank", {}).get(
            metric, {}
        )
        common = sorted(set(a) & set(b))
        if common:
            out.append(
                {
                    "metric": metric,
                    "n": len(common),
                    "mean_abs_diff": mean(abs(a[i] - b[i]) for i in common),
                    "same_pass_fail": mean(
                        (a[i] >= METRICS[metric][3]) == (b[i] >= METRICS[metric][3]) for i in common
                    ),
                }
            )
    return out


def write_disagreements(scores, k=10):
    ds = scores.get("hybrid_rerank", {})
    a, b = ds.get("deepeval_faithfulness", {}), ds.get("ragas_faithfulness", {})
    frozen = {r["id"]: r for r in read_jsonl(DATA_DIR / "frozen_hybrid_rerank.jsonl")}
    common = sorted(set(a) & set(b), key=lambda i: -abs(a[i] - b[i]))[:k]
    lines = [
        "# Faithfulness disagreements: DeepEval vs RAGAS (manual review)",
        "",
        "For each case, read the answer against the retrieved chunks and decide which judge is right.",
        "Fill in the verdict and a one-line reason. These labels are the ground truth for the write-up.",
        "",
    ]
    for i in common:
        r = frozen[i]
        lines += [
            f"## {i}: DeepEval {a[i]:.2f} vs RAGAS {b[i]:.2f}",
            "",
            f"**Question:** {r['question']}",
            "",
            f"**Answer:** {r['answer']}",
            "",
            f"**Ground truth:** {r['ground_truth']}",
            "",
            "**Retrieved chunks (first 2):**",
            "",
        ]
        for c in r["contexts"][:2]:
            lines += [
                f"> {c['source_file']} p.{c['page']}: " + c["text"][:700].replace("\n", " "),
                "",
            ]
        lines += [
            "**Your verdict** (supported / partly supported / hallucinated):",
            "",
            "**Which judge is right and why:**",
            "",
            "---",
            "",
        ]
    (RESULTS_DIR / "disagreements.md").write_text("\n".join(lines))
    return len(common)


def to_markdown(judge, e1, per_metric, pairs, coverage, e3, judges_cmp):
    md = [f"# Hallucination experiments: results (judge: {judge})", ""]
    md += ["## E1: judge validation on injected hallucinations", ""]
    md += [
        "| Metric | Pairs | Hallucination caught | Original flagged | Score dropped | Score inverted | Mean drop [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in e1:
        md.append(
            f"| {r['metric']} | {r['pairs']} | {r['hallucination_caught']:.0%} | {r['original_flagged']:.0%} | "
            f"{r['score_dropped']:.0%} | {r['score_inverted']:.0%} | {fmt_ci(r['mean_drop'])} |"
        )
    md += [
        "",
        "## E2: metrics on hybrid + rerank answers (groundedness scale: higher = more grounded)",
        "",
    ]
    md += [
        "| Metric | Framework | Measures | Mean [95% CI] | Judge errors | Median s/sample |",
        "|---|---|---|---|---|---|",
    ]
    for r in per_metric:
        md.append(
            f"| {r['metric']} | {r['framework']} | {r['measures']} | {fmt_ci(r['mean'])} | {r['errors']} | {r['median_seconds']} |"
        )
    md += [
        "",
        "| Metric A | Metric B | n | Spearman | Cohen's kappa (pass/fail) |",
        "|---|---|---|---|---|",
    ]
    for p in pairs:
        md.append(f"| {p['a']} | {p['b']} | {p['n']} | {p['spearman']:.2f} | {p['kappa']:.2f} |")
    if judges_cmp:
        md += [
            "",
            "### Inter-judge agreement (qwen3.8-27b vs gemini-3.5-flash)",
            "",
            "| Metric | n | Mean abs. difference | Same pass/fail |",
            "|---|---|---|---|",
        ]
        for r in judges_cmp:
            md.append(
                f"| {r['metric']} | {r['n']} | {r['mean_abs_diff']:.3f} | {r['same_pass_fail']:.0%} |"
            )
    md += [
        "",
        "## E3: dense vs hybrid + rerank",
        "",
        "| Config | In-scope answered | Out-of-scope refused |",
        "|---|---|---|",
    ]
    for c, v in coverage.items():
        md.append(
            f"| {c} | {v['in_scope_answered']}/{v['in_scope']} | {v['out_of_scope_refused']}/{v['out_of_scope']} |"
        )
    md += [
        "",
        "Paired on questions answered by both configs:",
        "",
        "| Metric | Paired n | Dense | Hybrid | Diff (hybrid - dense) [95% CI] | Significant |",
        "|---|---|---|---|---|---|",
    ]
    for r in e3:
        d = r["diff"]
        md.append(
            f"| {r['metric']} | {r['paired_n']} | {r['dense']:.3f} | {r['hybrid']:.3f} | "
            f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {'yes' if d['significant'] else 'no'} |"
        )
    e2e = [r for r in e3 if "end_to_end" in r]
    if e2e:
        md += [
            "",
            "End-to-end correctness (refused in-scope question = 0):",
            "",
            "| Metric | Dense | Hybrid |",
            "|---|---|---|",
        ]
        for r in e2e:
            md.append(
                f"| {r['metric']} | {fmt_ci(r['end_to_end']['dense'])} | {fmt_ci(r['end_to_end']['hybrid'])} |"
            )
    return "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge", default=DEFAULT_JUDGE)
    parser.add_argument("--second-judge", default="gemini-3.5-flash")
    args = parser.parse_args()

    scores, errors, seconds = load_scores(args.judge)
    e1 = e1_validation(scores)
    per_metric, pairs = e2_comparison(scores, errors, seconds)
    coverage, e3 = e3_ablation(scores)
    judges_cmp = inter_judge(args.judge, args.second_judge)
    n_dis = write_disagreements(scores)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "judge": args.judge,
        "e1": e1,
        "e2": {"metrics": per_metric, "pairs": pairs},
        "e3": {"coverage": coverage, "metrics": e3},
        "inter_judge": judges_cmp,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (RESULTS_DIR / "summary.md").write_text(
        to_markdown(args.judge, e1, per_metric, pairs, coverage, e3, judges_cmp)
    )
    print(
        f"wrote results/summary.md, results/summary.json, results/disagreements.md ({n_dis} cases)"
    )


if __name__ == "__main__":
    main()
