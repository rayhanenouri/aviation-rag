# Aviation RAG

**Question answering over EASA Airworthiness Directives and NASA engine reports, with page-level citations, measured retrieval, and refusal when the documents do not contain the answer.**

![CI](https://github.com/rayhanenouri/aviation-rag/actions/workflows/ci.yml/badge.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**[Guided demo](https://rayhanenouri.github.io/aviation-rag/)**: four questions showing exact-identifier lookup, table facts, dense vs hybrid retrieval and refusal, with the sources each answer used.

Maintenance engineers search long regulatory PDFs (AMM/CMM, Airworthiness Directives) by hand. I saw this during my internship at Tunisair Technics (EASA Part-145) and built this assistant to answer such questions with the exact source page, and to say "I don't have that information" instead of guessing.

## Key results

| Metric | Value | Measured on | Reproduce |
|---|---|---|---|
| Retrieval Hit@5 | **95%** (dense baseline: 70%) | 40 labelled questions, expected document + page | `python eval_retrieval.py` |
| Retrieval MRR | **0.69** (dense baseline: 0.51) | same | `python eval_retrieval.py` |
| In-scope questions wrongly refused | **15%** (6/40), down from 35% (14/40) with dense retrieval | 46-case answer set | `python -m src.evaluate --no-judge` |
| Out-of-scope questions refused | **5/6** | same | `python -m src.evaluate --no-judge` |
| Latency, end to end | **1.4 s** median, 3.9 s p90 (retrieval: 300 ms median) | 15 questions, CPU, Groq API | `python -m scripts.benchmark_latency` |

Hallucination and answer correctness are measured with LLM judges (DeepEval and RAGAS), after validating the judges themselves on injected hallucinations: see [experiments/hallucination](experiments/hallucination) (run in progress).

## How it works

```mermaid
flowchart LR
    Q[Question] --> D[Dense search<br/>all-MiniLM-L6-v2 + ChromaDB]
    Q --> B[BM25 keyword search<br/>keeps AD and part numbers intact]
    D --> F[Reciprocal rank fusion<br/>top 20 candidates]
    B --> F
    F --> R[Cross-Encoder rerank<br/>ms-marco-MiniLM-L-6-v2, top 5]
    R --> L[LLM: gpt-oss-120b on Groq<br/>answer only from context, cite page]
    L --> A[Answer + sources<br/>or explicit refusal]
    R --> M[MCP server<br/>search tools for agents]
```

- **Chunking:** 512 characters, 128 overlap, with source file and page kept as metadata.
- **Why hybrid:** Airworthiness Directives are full of exact identifiers (`2024-0038`, part numbers) that embeddings blur and BM25 matches; fusing by rank avoids calibrating two score scales.
- **Why rerank:** a cross-encoder reads question and chunk together; it is slower (about 300 ms on CPU for 20 candidates) but lifted Hit@1 from 47.5% to 55%.
- **Refusal:** the prompt restricts answers to the retrieved context; the refusal rate is tracked on both in-scope (false refusals) and out-of-scope questions.

## Evaluation

| Layer | What is measured | Code | Data |
|---|---|---|---|
| Retrieval | Hit@1, Hit@5, MRR, latency for dense, hybrid, hybrid + rerank | `eval_retrieval.py` | `eval_dataset.json` (expected file and page), `retrieval_results.json` |
| Answers | False refusals, out-of-scope refusals; LLM-judge faithfulness and relevancy | `src/evaluate.py` | `evaluation_report.json` |
| Hallucination | DeepEval vs RAGAS (incl. NVIDIA groundedness metrics), judge validation on injected hallucinations, dense vs hybrid ablation with bootstrap CIs | `experiments/hallucination/` | frozen outputs and scores in `experiments/hallucination/` |

### Retrieval ablation (40 questions)

| Setup | Hit@1 | Hit@5 | MRR | Median latency |
|---|---|---|---|---|
| Dense (baseline) | 42.5% | 70% | 0.51 | 11 ms |
| Hybrid (BM25 + embeddings, RRF) | 47.5% | 85% | 0.63 | 12 ms |
| Hybrid + Cross-Encoder rerank | **55%** | **95%** | **0.69** | 340 ms |

The judge for LLM-based metrics is `qwen3.8-27b`, a different model family from the generator, at temperature 0.

## MCP server

The retrieval pipeline is exposed as an [MCP](https://modelcontextprotocol.io) server, so agents and MCP clients (Claude Desktop, IDEs, agent frameworks) can search the documents and cite the exact page.

| Tool | What it does |
|---|---|
| `search_aviation_docs(query, top_k=5)` | Hybrid retrieval + rerank; returns chunks with `source_file`, `page`, relevance `score`, `text` |
| `list_documents()` | Indexed documents and their number of chunks |

```bash
aviation-rag-mcp                               # stdio
aviation-rag-mcp --transport streamable-http   # HTTP
python -m mcp_server.demo_client               # starts the server and calls both tools
```

The tools wrap the same `HybridRetriever` as the app; the retriever is injected into `build_server()` so the protocol tests run without models; tools are annotated read-only; logs go to stderr so stdout carries only protocol messages.

## Quickstart

```bash
git clone https://github.com/rayhanenouri/aviation-rag.git && cd aviation-rag
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev]"
cp .env.example .env            # add GROQ_API_KEY (free at console.groq.com)

python ingest.py                # builds the index from docs/
streamlit run app.py            # web interface
make demo                       # guided tour, interactive (demo/app.py)
make demo-docker                # same, in the Docker image (CPU-only torch, index built in)
pytest                          # unit and protocol tests, no API key needed
```

## Repository layout

```
src/                      pipeline: loading, vector store, hybrid retriever, RAG, evaluation
mcp_server/               MCP server and demo client
demo/                     guided tour: live app, recorder, static site for GitHub Pages
experiments/hallucination judge validation, DeepEval vs RAGAS, retrieval ablation
scripts/                  latency benchmark, manual smoke checks
tests/                    pytest suite (runs in CI)
docs/                     source PDFs (public EASA and NASA documents)
app.py, ingest.py         Streamlit interface, indexing
eval_retrieval.py         retrieval evaluation
```

## Limitations

- Short, bare queries (e.g. "36 months") retrieve worse than full questions: phrasing matters, not only chunking.
- Boilerplate repeated across Airworthiness Directives can outrank the chunk that holds the answer.
- 6 of 40 in-scope questions are still refused, and 1 of 6 out-of-scope questions is answered. Generation is not fully deterministic: two runs gave the same totals, but one refused question differed.
- Small corpus (5 documents) and evaluation set (46 questions): differences of a few points are within noise.
- Research prototype: always use the current revision of a directive from the official EASA source.

## Roadmap

- Query rewriting for short queries; boilerplate filtering at ingestion
- LangSmith tracing; Docker image

## Tech stack

Python 3.12 · LangChain · ChromaDB · sentence-transformers 3.3.1 (all-MiniLM-L6-v2, ms-marco-MiniLM-L-6-v2 cross-encoder) · rank-bm25 0.2.2 · Groq (gpt-oss-120b) · MCP Python SDK 2 · DeepEval 4.2 · RAGAS 0.4 (eval environment) · Streamlit 1.41 · Plotly · pytest · GitHub Actions

## Author

**Rayhane Nouri**, engineering student, ENSIT Tunisia · [GitHub](https://github.com/rayhanenouri) · [LinkedIn](https://www.linkedin.com/in/rayhane-nouri-engineer/)
