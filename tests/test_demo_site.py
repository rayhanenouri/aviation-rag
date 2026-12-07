"""The static demo renders from recorded outputs, escapes model text, and shows the key sections."""

import json
from pathlib import Path

from demo.build_site import build, render_answer

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text())


def test_model_output_is_escaped_and_only_bold_is_kept():
    assert render_answer("**1 fault mode**<script>x</script>") == (
        "<strong>1 fault mode</strong>&lt;script&gt;x&lt;/script&gt;"
    )


def test_page_renders_every_recorded_step_and_the_committed_results():
    tour = load("demo/site/tour.json")
    page = build(
        tour,
        load("retrieval_results.json"),
        load("evaluation_report.json"),
        load("benchmarks/latency.json"),
    )
    for step in tour["steps"]:
        assert step["question"].split()[0] in page
    assert tour["git_sha"] in page and "expected page" in page
    assert "95%" in page and "6/40" in page
