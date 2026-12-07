"""Guided public demo: a 4-step tour of what the assistant does well and where it refuses.

Run locally: streamlit run demo/app.py   (needs GROQ_API_KEY and the index from `python ingest.py`)
Every number on this page is read from the committed result files, so the demo cannot drift
from the README.
"""

import json
import logging
import math
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # hosted runners start in demo/, the app imports src/ and demo/
    sys.path.insert(0, str(ROOT))

from demo.guard import SESSION_LIMIT, DailyQuota, validate_question  # noqa: E402
from demo.tour import TOUR  # noqa: E402

REPO_URL = "https://github.com/rayhanenouri/aviation-rag"
QUOTA = DailyQuota(Path("/tmp/aviation-rag-demo/quota.json"))
log = logging.getLogger("demo")


def load_json(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


@st.cache_resource(
    show_spinner="Loading the index and models (first visit after a restart: ~1 min)..."
)
def load_pipeline():
    from src.document_loader import AviationDocumentLoader
    from src.rag_pipeline import AviationRAG
    from src.vector_store import AviationVectorStore

    index_dir = ROOT / "data" / "chroma_db"
    vs = AviationVectorStore(persist_dir=str(index_dir))
    if index_dir.exists():
        vs.load_existing()
    else:  # fresh deployment: build the index from the committed PDFs (about a minute on CPU)
        vs.create_vector_store(AviationDocumentLoader(docs_dir=str(ROOT / "docs")).load_all())
    return AviationRAG(vs)


@st.cache_data
def reference_answers() -> dict:
    return {q["question"]: q for q in load_json("eval_dataset.json")}


def relevance(score: float) -> float:
    return 100 / (1 + math.exp(-score))


def ask(question: str):
    """Run the full pipeline under the usage limits; returns the result or None."""
    used = st.session_state.setdefault("questions_used", 0)
    if used >= SESSION_LIMIT:
        st.warning(f"This demo allows {SESSION_LIMIT} questions per visit (free LLM quota).")
        return None
    if not QUOTA.consume():
        st.warning("The demo's daily question budget is used up. Please come back tomorrow.")
        return None
    st.session_state.questions_used = used + 1
    try:
        with st.spinner("Retrieving and generating..."):
            return load_pipeline().query(question)
    except Exception:  # noqa: BLE001 - provider errors vary; the visitor needs a clear message
        log.exception("query failed")
        st.error("The language model API is busy (free tier). Please retry in a minute.")
        return None


def show_answer(result: dict) -> None:
    st.markdown(result["answer"])
    with st.expander(f"Sources ({len(result['sources'])} chunks sent to the LLM)"):
        for i, src in enumerate(result["sources"], 1):
            st.markdown(
                f"**#{i} `{src['file']}` page {src['page']}**, "
                f"relevance {src['similarity_score']:.0f}%"
            )
            st.caption(src["content"].replace("\n", " ") + "...")


def tour_tab() -> None:
    st.markdown("Four questions, each showing one design choice. Each runs the live pipeline.")
    refs = reference_answers()
    for step in TOUR:
        with st.container(border=True):
            st.subheader(step["title"])
            st.markdown(f"> {step['question']}")
            st.caption(step["why"])
            ref = refs.get(step["question"], {})
            if st.button("Run this step", key=step["title"]):
                if step.get("compare"):
                    left, right = st.columns(2)
                    show_comparison(left, right, step["question"], ref)
                result = ask(step["question"])
                if result:
                    show_answer(result)
                if ref.get("ground_truth"):
                    st.info(f"Reference answer from the evaluation set: {ref['ground_truth']}")
                elif ref and not ref.get("in_scope", True):
                    st.info("Expected behaviour (evaluation set): refuse, no answer exists.")


def show_comparison(left, right, question: str, ref: dict) -> None:
    rag = load_pipeline()
    columns = (
        (
            left,
            "Dense only (baseline)",
            rag.vector_store.similarity_search_with_score(question, k=5),
        ),
        (right, "Hybrid + rerank (live app)", rag.retriever.retrieve(question, k=5)),
    )
    for column, label, hits in columns:
        with column:
            st.markdown(f"**{label}**")
            for rank, (doc, _) in enumerate(hits, 1):
                meta = doc.metadata
                found = meta["source_file"] == ref.get("expected_file") and meta[
                    "page_number"
                ] == ref.get("expected_page")
                st.markdown(
                    f"{rank}. `{meta['source_file']}` p.{meta['page_number']}"
                    + (" ✅ **expected page**" if found else "")
                )


def ask_tab() -> None:
    st.markdown(
        "The index holds 4 EASA Airworthiness Directives (A320 galleys, A330 freighter "
        "conversion, Falcon 7X slats, engine LPT rear frame) and the NASA C-MAPSS report."
    )
    left = SESSION_LIMIT - st.session_state.get("questions_used", 0)
    question = st.text_input(
        "Your question", placeholder="Which engines does EASA AD 2026-0161 apply to?"
    )
    st.caption(f"{max(0, left)} questions left in this visit, shared with the guided tour.")
    if st.button("Ask", type="primary"):
        error = validate_question(question)
        if error:
            st.warning(error)
        elif (result := ask(question.strip())) is not None:
            show_answer(result)


def results_tab() -> None:
    retrieval = load_json("retrieval_results.json")
    st.markdown(f"**Retrieval ablation** ({retrieval['questions']} labelled questions)")
    st.table(
        [
            {
                "Setup": name,
                "Hit@1": f"{s['hit@1']:.1%}",
                "Hit@5": f"{s['hit@5']:.0%}",
                "MRR": f"{s['mrr']:.2f}",
                "Median latency": f"{s['median_ms']:.0f} ms",
            }
            for name, s in retrieval["setups"].items()
        ]
    )
    report = load_json("evaluation_report.json")
    latency = load_json("benchmarks/latency.json")
    st.markdown(
        f"**Answers** ({report['questions']} questions): in-scope questions wrongly refused "
        f"{report['in_scope_wrongly_refused']}, out-of-scope questions refused "
        f"{report['out_of_scope_refused']}.  \n"
        f"**Latency** ({latency['questions']} questions, CPU): retrieval "
        f"{latency['retrieval_ms']['median']} ms median, end to end "
        f"{latency['end_to_end_s']['median']} s median / {latency['end_to_end_s']['p90']} s p90."
    )
    st.markdown(
        "**Known limitations**\n"
        '- Short, bare queries ("36 months") retrieve worse than full questions.\n'
        "- Boilerplate repeated across directives can outrank the chunk with the answer.\n"
        "- Dates: an answer can confuse a directive's issue date with its effective date. "
        "Hallucination is measured with DeepEval and RAGAS judges in "
        f"[experiments/hallucination]({REPO_URL}/tree/main/experiments/hallucination).\n"
        "- Research prototype: use the current directive from the official EASA source."
    )


def main() -> None:
    st.set_page_config(page_title="Aviation RAG demo", page_icon="✈️", layout="wide")
    st.title("Aviation RAG: cited answers from EASA directives")
    st.markdown(
        "Ask maintenance questions about Airworthiness Directives and a NASA engine report. "
        "Answers cite the source page, and the assistant refuses when the documents do not "
        f"contain the answer. [Code and evaluation on GitHub]({REPO_URL})"
    )
    retrieval = load_json("retrieval_results.json")["setups"]
    report = load_json("evaluation_report.json")
    latency = load_json("benchmarks/latency.json")
    cols = st.columns(4)
    cols[0].metric(
        "Retrieval Hit@5",
        f"{retrieval['hybrid + rerank']['hit@5']:.0%}",
        f"{retrieval['hybrid + rerank']['hit@5'] - retrieval['dense (baseline)']['hit@5']:+.0%} vs dense",
    )
    cols[1].metric("In-scope wrongly refused", report["in_scope_wrongly_refused"])
    cols[2].metric("Out-of-scope refused", report["out_of_scope_refused"])
    cols[3].metric("Median answer time", f"{latency['end_to_end_s']['median']} s")

    tour, own, results = st.tabs(["Guided tour", "Ask your own question", "How it was evaluated"])
    with tour:
        tour_tab()
    with own:
        ask_tab()
    with results:
        results_tab()
    st.caption(
        "Generation: gpt-oss-120b on Groq · Retrieval: BM25 + all-MiniLM-L6-v2, reciprocal rank "
        "fusion, ms-marco-MiniLM-L-6-v2 reranker · Built by Rayhane Nouri"
    )


main()
