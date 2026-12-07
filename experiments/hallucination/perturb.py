"""E1: build controlled hallucinations to validate the judges before trusting them.

For an answered in-scope sample, change exactly one fact (AD number, date, or number) whose original
value appears in the retrieved context. The original claim is therefore supported and the perturbed
claim is not, which gives a known label: a good hallucination metric must score the perturbed answer
lower. Deterministic (seeded selection, rule-based edits), no LLM involved.

Usage: python -m experiments.hallucination.perturb [--n 20] [--seed 13]
"""

import argparse
import random
import re
from typing import Optional, Tuple

from experiments.hallucination.common import DATA_DIR, append_jsonl, read_jsonl

MONTHS = (
    "January February March April May June July August September October November December"
).split()
AD_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{4})((?:R\d+)?)\b")
DATE_RE = re.compile(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})\b")
NUMBER_RE = re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?)(?![\w-])")


def normalize(text: str) -> str:
    """Unify unicode hyphens and spaces the generator emits (e.g. 2024‑0038) so facts match."""
    for ch in "‐‑‒–—":
        text = text.replace(ch, "-")
    for ch in "   ":
        text = text.replace(ch, " ")
    return text


def _date_in(context: str, day: int, month: str, year: str) -> bool:
    return re.search(rf"\b0?{day} {month} {year}\b", context) is not None


def _number_in(context: str, value: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", context) is not None


def perturb_answer(answer: str, context: str) -> Optional[Tuple[str, dict]]:
    """Return (perturbed answer, edit record) or None if no context-supported fact can be changed.

    The substitute value must NOT occur anywhere in the context; otherwise the altered claim could
    still be supported and the 'hallucinated' label would be wrong.
    """
    answer, context = normalize(answer), normalize(context)

    for m in AD_RE.finditer(answer):
        if m.group(0) in context:
            serial = f"{(int(m.group(2)) + 7) % 10000:04d}"
            new = f"{m.group(1)}-{serial}{m.group(3)}"
            if new not in context:
                return _apply(answer, m, new, "ad_number")

    for m in DATE_RE.finditer(answer):
        day, month, year = int(m.group(1)), m.group(2), m.group(3)
        if _date_in(context, day, month, year):
            new_day = (day + 8) % 28 + 1
            if not _date_in(context, new_day, month, year):
                return _apply(answer, m, f"{new_day} {month} {year}", "date")

    for m in NUMBER_RE.finditer(answer):
        value = m.group(1)
        if len(value.replace(".", "")) < 2 or not _number_in(context, value):
            continue  # skip single digits (list markers, page refs) and unsupported numbers
        if "." in value:
            new = f"{float(value) * 1.5:.{len(value.split('.')[1])}f}"
        else:
            new = str(int(value) + max(1, round(int(value) * 0.3)))
        if not _number_in(context, new):
            return _apply(answer, m, new, "number")
    return None


def _apply(answer: str, match: re.Match, new: str, kind: str) -> Tuple[str, dict]:
    perturbed = answer[: match.start()] + new + answer[match.end() :]
    return perturbed, {"kind": kind, "original": match.group(0), "perturbed": new}


def build(n: int, seed: int) -> None:
    frozen = read_jsonl(DATA_DIR / "frozen_hybrid_rerank.jsonl")
    candidates = []
    for row in frozen:
        if not row["in_scope"] or row["refused"]:
            continue
        context = "\n".join(c["text"] for c in row["contexts"])
        result = perturb_answer(row["answer"], context)
        if result:
            candidates.append((row, result))

    random.Random(seed).shuffle(candidates)
    out = DATA_DIR / "perturbed.jsonl"
    if out.exists():
        out.unlink()  # rebuilt from scratch so the file always matches (n, seed)
    for row, (perturbed, edit) in sorted(candidates[:n], key=lambda c: c[0]["id"]):
        base = {k: row[k] for k in ("question", "ground_truth", "contexts", "in_scope")}
        append_jsonl(
            out,
            [
                {
                    **base,
                    "id": f"{row['id']}_orig",
                    "pair": row["id"],
                    "label": "original",
                    "answer": normalize(row["answer"]),
                    "edit": None,
                },
                {
                    **base,
                    "id": f"{row['id']}_pert",
                    "pair": row["id"],
                    "label": "hallucinated",
                    "answer": perturbed,
                    "edit": edit,
                },
            ],
        )
    print(f"{len(candidates)} perturbable answers, kept {min(n, len(candidates))} pairs -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    build(args.n, args.seed)


if __name__ == "__main__":
    main()
