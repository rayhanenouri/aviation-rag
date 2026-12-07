# Aviation RAG

Retrieval-augmented generation for aviation maintenance documentation (EASA AD, NASA reports). Built following hands-on work with CFM56 engines at Tunisair Technics.

![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)
![CI](https://github.com/rayhanenouri/aviation-rag/workflows/CI/badge.svg)

## Results

| Metric | Value |
|--------|-------|
| Query resolution | 82% (9/11) |
| Out-of-scope refusal | 83% (5/6) |
| Response time | <500ms |
| Test cases | 46 |

False refusals on in-scope questions: 15% (6/40), down from 35% (14/40) after moving hybrid + rerank retrieval into the live pipeline.

## Retrieval Experiments

Compared three retrieval setups on 40 labelled questions (`eval_retrieval.py`, results in `retrieval_results.json`):

| Setup | Hit@1 | Hit@5 | MRR | Median latency |
|-------|-------|-------|-----|----------------|
| Dense (baseline) | 42.5% | 70% | 0.51 | 17 ms |
| Hybrid (BM25 + embeddings) | 47.5% | 85% | 0.63 | 16 ms |
| Hybrid + Cross-Encoder reranking | 55% | 95% | 0.69 | 432 ms |

Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` over a pool of 20 candidates.

## MCP Server

The retrieval pipeline is also exposed as an [MCP](https://modelcontextprotocol.io) server, so agents and MCP clients (Claude Desktop, IDEs, agent frameworks) can search the documents and cite the exact page.

| Tool | What it does |
|------|--------------|
| `search_aviation_docs(query, top_k=5)` | Hybrid retrieval + Cross-Encoder rerank; returns chunks with `source_file`, `page`, relevance `score`, `text` |
| `list_documents()` | Indexed documents and their number of chunks |

```bash
aviation-rag-mcp                               # stdio (after pip install -e .)
aviation-rag-mcp --transport streamable-http   # HTTP
python -m mcp_server.demo_client               # starts the server and calls both tools
pytest                                         # protocol tests with a fake retriever, no models needed
```

```
search_aviation_docs('When was EASA AD 2024-0038 issued and when did it become effective?') ->
  #1 easa_ad_a320.pdf p.1 (score 5.45): 'EASA AD No.: 2024-0038 ...'
  #2 easa_ad_a320.pdf p.2 (score 4.88): 'this development EASA issued EASA AD 2021-0183R1 ...'
  #3 easa_ad_a320.pdf p.1 (score 4.86): 'Issued: 05 February 2024 ...'
```

Design: the tools wrap the same `HybridRetriever` the app uses (no duplicated logic); the retriever is injected into `build_server()` so tests run without models; models load on the first tool call; tools are annotated read-only; logs go to stderr so stdout carries only protocol messages.

Claude Desktop config:

```json
{ "mcpServers": { "aviation-rag": { "command": "/path/to/aviation-rag/.venv/bin/aviation-rag-mcp" } } }
```

## Architecture

```
PDFs → Document Loader → Text Splitter (500 chars)
  → Embeddings (all-MiniLM-L6-v2) → ChromaDB
  → Hybrid retrieval (BM25 + dense, RRF fusion) → Cross-Encoder rerank (Top-K=5)
  → LLM (Groq gpt-oss-120b, temp=0.1) → Answer + Sources
```

Evaluated with DeepEval (Gemini-3.5-Flash judge, faithfulness ≥0.7, relevancy ≥0.5).

## Setup

```bash
git clone https://github.com/rayhanenouri/aviation-rag.git
cd aviation-rag

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Add GROQ_API_KEY to .env
cp .env.example .env
```

## Usage

```bash
# Ingest documents (place PDFs in docs/ first)
python ingest.py

# Launch interface
streamlit run app.py
```

### Python API

```python
from src.vector_store import AviationVectorStore
from src.rag_pipeline import AviationRAG

vs = AviationVectorStore()
vs.load_existing()
rag = AviationRAG(vs)

result = rag.query("What are compliance requirements for A320 ADs?")
print(result['answer'])
```

### Evaluation

```bash
python src/evaluate.py              # With judge (needs GEMINI_API_KEY)
python src/evaluate.py --no-judge   # Refusal detection only
```

## Project Structure

```
aviation-rag/
├── src/
│   ├── document_loader.py    # PDF loading & chunking
│   ├── vector_store.py       # ChromaDB wrapper
│   ├── rag_pipeline.py       # Query orchestration
│   └── evaluate.py           # DeepEval metrics
├── app.py                    # Streamlit interface
├── ingest.py                 # Data ingestion
├── requirements.txt
├── eval_dataset.json         # 46 test cases
└── evaluation_report.json    # Latest results
```

## Tech Stack

- LangChain 0.3.17 (orchestration)
- ChromaDB 1.1.0 (vector store)
- Sentence Transformers 3.3.1 (all-MiniLM-L6-v2 embeddings)
- Groq API (gpt-oss-120b generation)
- Google GenAI (gemini-3.5-flash evaluation judge)
- DeepEval 0.2.10 + RAGAS 0.2.10 (metrics)
- Streamlit 1.41.1 (interface)

## Next Steps

See [future_improvements.md](future_improvements.md):
- LangSmith tracing
- FastAPI REST backend
- Docker containerization

## License

MIT

## Author

Rayhane Nouri  
Electrical Engineering, ENSIT Tunisia  
[GitHub](https://github.com/rayhanenouri) | [LinkedIn](https://www.linkedin.com/in/rayhane-nouri-es-engineer/)
