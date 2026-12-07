"""Render the static GitHub Pages demo from recorded outputs and committed result files.

Inputs: demo/site/tour.json (from demo/record_tour.py), retrieval_results.json,
evaluation_report.json, benchmarks/latency.json. No API key or model is needed, so CI can
rebuild the page on every merge. Usage: python -m demo.build_site [--out _site]
"""

import argparse
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/rayhanenouri/aviation-rag"

CSS = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#59636e;--card:#f6f8fa;--line:#d1d9e0;--accent:#0b5cad;--ok:#1a7f37;--hl:#dafbe1}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9198a1;--card:#151b23;--line:#30363d;--accent:#4493f8;--ok:#3fb950;--hl:#12261e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}h1{font-size:30px;margin:0 0 8px}h2{margin:44px 0 12px;font-size:22px}
h3{margin:0 0 6px;font-size:18px}a{color:var(--accent)}.lead{font-size:18px;color:var(--muted);margin:0 0 18px}
.buttons a{display:inline-block;margin:0 8px 8px 0;padding:8px 14px;border:1px solid var(--line);border-radius:6px;text-decoration:none;font-weight:600}
.buttons a.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0}
.metric{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px}.metric b{display:block;font-size:26px}
.metric span{color:var(--muted);font-size:14px}.note{border-left:4px solid var(--accent);background:var(--card);padding:10px 14px;border-radius:4px;font-size:14px;color:var(--muted)}
.step{border:1px solid var(--line);border-radius:10px;padding:20px;margin:18px 0}.q{font-size:17px;font-weight:600;margin:10px 0}
.why{color:var(--muted);margin:0 0 14px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media (max-width:700px){.cols{grid-template-columns:1fr}}
.panel{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}.panel h4{margin:0 0 8px;font-size:14px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
ol{margin:0;padding-left:22px}li.exp{background:var(--hl);font-weight:600}.tag{color:var(--ok);font-weight:700;font-size:13px}
.answer{margin-top:14px}.answer .text{font-size:16px}.ref{margin-top:10px;font-size:14px;color:var(--muted)}
details{margin-top:10px}summary{cursor:pointer;color:var(--accent);font-size:14px}.src{font-size:13px;margin:8px 0;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{border-bottom:1px solid var(--line);padding:8px;text-align:left}th{color:var(--muted);font-weight:600}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:14px}pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;overflow-x:auto}
footer{margin-top:48px;color:var(--muted);font-size:14px}
"""


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def render_answer(text: str) -> str:
    """Escape model output, then allow only bold and line breaks."""
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc(text))
    return out.replace("\n", "<br>")


def ranked(hits: list) -> str:
    items = []
    for h in hits:
        label = f"<code>{esc(h['file'])}</code> p.{esc(h['page'])}"
        if h["expected"]:
            items.append(f'<li class="exp">{label} <span class="tag">expected page</span></li>')
        else:
            items.append(f"<li>{label}</li>")
    return "<ol>" + "".join(items) + "</ol>"


def render_step(step: dict) -> str:
    if step.get("reference"):
        ref = f"Reference answer from the evaluation set: {esc(step['reference'])}"
    elif not step.get("in_scope", True):
        ref = "Expected behaviour (evaluation set): refuse, the documents contain no answer."
    else:
        ref = ""
    sources = "".join(
        f'<div class="src"><b>#{i} {esc(s["file"])} p.{esc(s["page"])}</b>, relevance '
        f'{esc(s["relevance"])}%<br>{esc(s["snippet"])}...</div>'
        for i, s in enumerate(step["sources"], 1)
    )
    has_expected = any(h["expected"] for h in step["dense"] + step["hybrid"])
    retrieval = (
        '<div class="cols">'
        f'<div class="panel"><h4>Dense only (baseline)</h4>{ranked(step["dense"])}</div>'
        f'<div class="panel"><h4>Hybrid + rerank (used)</h4>{ranked(step["hybrid"])}</div>'
        "</div>"
        if has_expected
        else ""
    )
    return (
        f'<section class="step"><h3>{esc(step["title"])}</h3>'
        f'<p class="q">&ldquo;{esc(step["question"])}&rdquo;</p><p class="why">{esc(step["why"])}</p>'
        f"{retrieval}"
        f'<div class="answer panel"><h4>Answer ({esc(step["seconds"])} s)</h4>'
        f'<div class="text">{render_answer(step["answer"])}</div>'
        + (f'<div class="ref">{ref}</div>' if ref else "")
        + f"<details><summary>Sources sent to the LLM ({len(step['sources'])} chunks)</summary>"
        f"{sources}</details></div></section>"
    )


def build(tour: dict, retrieval: dict, report: dict, latency: dict) -> str:
    setups = retrieval["setups"]
    best, base = setups["hybrid + rerank"], setups["dense (baseline)"]
    metrics = [
        (f"{best['hit@5']:.0%}", f"retrieval Hit@5 (dense baseline {base['hit@5']:.0%})"),
        (f"{best['mrr']:.2f}", f"retrieval MRR (dense baseline {base['mrr']:.2f})"),
        (report["in_scope_wrongly_refused"], "in-scope questions wrongly refused (dense: 14/40)"),
        (report["out_of_scope_refused"], "out-of-scope questions refused"),
    ]
    rows = "".join(
        f"<tr><td>{esc(name)}</td><td>{s['hit@1']:.1%}</td><td>{s['hit@5']:.0%}</td>"
        f"<td>{s['mrr']:.2f}</td><td>{s['median_ms']:.0f} ms</td></tr>"
        for name, s in setups.items()
    )
    steps = "".join(render_step(s) for s in tour["steps"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aviation RAG: guided demo</title>
<meta name="description" content="Cited answers from EASA Airworthiness Directives: hybrid retrieval, reranking, refusal, measured.">
<style>{CSS}</style></head><body><main>
<h1>Aviation RAG: cited answers from EASA directives</h1>
<p class="lead">Question answering over EASA Airworthiness Directives and a NASA engine report.
Answers cite the source page; the assistant refuses when the documents do not contain the answer.</p>
<div class="buttons"><a class="primary" href="{REPO_URL}">Code and evaluation on GitHub</a>
<a href="#run">Run it yourself</a><a href="#evaluation">How it was evaluated</a></div>
<div class="metrics">{"".join(f'<div class="metric"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for v, k in metrics)}</div>
<p class="note">Recorded run of the live pipeline on {esc(tour["recorded_at"])}, commit
<a href="{REPO_URL}/commit/{esc(tour["git_sha"])}"><code>{esc(tour["git_sha"])}</code></a>.
Outputs are saved verbatim by <code>demo/record_tour.py</code> and not edited.
Generation: {esc(tour["generator"])}. Retrieval: {esc(tour["retrieval"])}.</p>

<h2>Guided tour</h2>
<p>Four questions, each showing one design choice. Highlighted rows mark the page the evaluation set expects.</p>
{steps}

<h2 id="evaluation">How it was evaluated</h2>
<p><b>Retrieval ablation</b> on {esc(retrieval["questions"])} labelled questions (expected document and page):</p>
<table><tr><th>Setup</th><th>Hit@1</th><th>Hit@5</th><th>MRR</th><th>Median latency</th></tr>{rows}</table>
<p><b>Answers</b> ({esc(report["questions"])} questions): in-scope questions wrongly refused
{esc(report["in_scope_wrongly_refused"])}, out-of-scope questions refused {esc(report["out_of_scope_refused"])}.
<b>Latency</b> ({esc(latency["questions"])} questions, CPU): retrieval {esc(latency["retrieval_ms"]["median"])} ms median,
end to end {esc(latency["end_to_end_s"]["median"])} s median, {esc(latency["end_to_end_s"]["p90"])} s p90.</p>
<p><b>Hallucination:</b> DeepEval and RAGAS judges, validated on injected hallucinations, in
<a href="{REPO_URL}/tree/main/experiments/hallucination">experiments/hallucination</a>.</p>
<p><b>Known limitations</b></p><ul>
<li>Short, bare queries ("36 months") retrieve worse than full questions.</li>
<li>Boilerplate repeated across directives can outrank the chunk with the answer.</li>
<li>The page number written inside an answer comes from the LLM and can be wrong; the listed sources carry the real page.</li>
<li>Research prototype: use the current directive from the official EASA source.</li></ul>

<h2 id="run">Run it yourself</h2>
<pre>git clone {REPO_URL}.git &amp;&amp; cd aviation-rag
python3.12 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -r requirements.txt &amp;&amp; pip install -e ".[dev]"
cp .env.example .env        # add a free GROQ_API_KEY
python ingest.py            # build the index from docs/
make demo                   # interactive version of this tour</pre>
<p>The retrieval pipeline is also available to agents as an MCP server: see the
<a href="{REPO_URL}#mcp-server">README</a>.</p>
<footer>Built by Rayhane Nouri · <a href="https://www.linkedin.com/in/rayhane-nouri-engineer/">LinkedIn</a> ·
<a href="{REPO_URL}">GitHub</a></footer>
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="_site")
    args = parser.parse_args()
    load = lambda name: json.loads((ROOT / name).read_text())  # noqa: E731
    page = build(
        load("demo/site/tour.json"),
        load("retrieval_results.json"),
        load("evaluation_report.json"),
        load("benchmarks/latency.json"),
    )
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    main()
