# Decisions Log

Design decisions for this project, with what I measured afterwards. Numbers come from the
files in this repository (`retrieval_results.json`, `evaluation_report.json`, `benchmarks/`).

## 2026-10 - Refuse instead of guessing
**Context:** In aircraft maintenance a confident wrong answer (a wrong interval, a wrong AD
number) is worse than no answer. LLMs fill gaps with plausible text.
**Decision:** The prompt allows answers only from the retrieved context and gives one fixed
refusal sentence when the answer is not there. Refusals are counted on both sides: out-of-scope
questions that should be refused, and in-scope questions refused by mistake.
**Why:** Measuring only correct refusals would reward an assistant that refuses everything. The
false refusal rate keeps the trade-off honest.
**Result:** 5 of 6 out-of-scope questions refused. False refusals were 35% (14/40) with dense
retrieval, which showed that most refusals came from retrieval misses, not from the prompt.

## 2026-10 - Small chunks and a small local embedding model
**Context:** Airworthiness Directives are short, dense documents. I wanted everything to run on
a laptop CPU at no cost.
**Decision:** 512-character chunks with 128 overlap, page number kept as metadata;
all-MiniLM-L6-v2 embeddings in ChromaDB.
**Why:** Small chunks keep one requirement per chunk and make page citations precise. A small
model embeds the whole corpus in seconds on CPU.
**Result:** Dense baseline Hit@5 70% (28/40). Good enough to start, and it gave me a baseline
to compare against.

## 2026-12 - Measure retrieval at page level before changing anything
**Context:** I could not tell whether wrong answers came from retrieval or from the LLM.
**Decision:** 40 labelled questions, 8 per document, each with the expected file and page. A
hit counts only when that exact page is retrieved.
**Why:** Page level is strict, and it matches what an engineer needs: the page to check in
the document.
**Result:** This set drove the next two decisions. Limits: 40 questions and 5 documents, and the
setups were compared on the same questions (larger held-out set planned in #64).

## 2026-12 - Hybrid retrieval (BM25 + embeddings, reciprocal rank fusion)
**Context:** Embeddings missed questions built around identifiers like "AD 2024-0038", serial
numbers or part numbers. They match meaning, not exact strings.
**Decision:** Run BM25 keyword search next to dense search and merge the two rankings with
reciprocal rank fusion (k=60).
**Why:** BM25 matches identifiers exactly. Rank fusion avoids calibrating two different score
scales against each other.
**Result:** Hit@5 70% to 85%, MRR 0.51 to 0.63, at the same latency (about 12 ms).

## 2026-12 - Cross-Encoder reranking
**Context:** With hybrid retrieval the right page was often in the candidates but not near the
top.
**Decision:** Rerank the top 20 fused candidates with cross-encoder/ms-marco-MiniLM-L-6-v2 and
keep the best 5.
**Why:** A cross-encoder reads the question and the chunk together, so it judges relevance
better than comparing two separate embeddings. The cost is latency.
**Result:** Hit@5 85% to 95% (38/40), Hit@1 47.5% to 55%, MRR 0.69. Retrieval went from about
12 ms to about 340 ms, acceptable because the full answer takes 1.4 s median and most of that is
the LLM. In the live app false refusals dropped from 35% to 15% (6/40).

## 2026-12 - MCP server in the same repository, on the same retriever
**Context:** I wanted agents and MCP clients to use the retrieval, not only the web app.
**Decision:** An MCP server with two read-only tools (search, list documents) that wraps the
same HybridRetriever as the app, inside this repository.
**Why:** One retrieval implementation means the evaluation numbers also hold for the MCP tools.
Injecting the retriever lets the protocol tests run in CI without loading models.
**Result:** 6 protocol tests in CI. Next: an answer tool that takes citations from chunk
metadata, because the LLM sometimes writes a wrong page number in its text (#66).

## 2026-12 - Validate the LLM judges before trusting them
**Context:** I wanted to measure hallucinations with DeepEval and RAGAS, but an LLM judge can
itself be wrong, and the two frameworks define faithfulness differently.
**Decision:** Freeze the generated answers first, inject one wrong fact into 20 correct answers,
and check which metrics catch them. The judge (qwen3.8-27b) is from a different model family than
the generator (gpt-oss-120b). RAGAS runs in a separate environment because its dependencies
conflict with the app.
**Why:** A metric that cannot catch a planted wrong fact should not be used to compare systems.
Freezing outputs means every metric scores exactly the same answers.
**Result:** In progress (#65). The free judge quota allows about 14 samples per day, so the runs
resume daily.

## 2026-12 - Static recorded demo instead of a hosted app
**Context:** Free hosts for Python apps either sleep when idle or have 512 MB of memory, and the
app needs about 1 GB (PyTorch plus two models).
**Decision:** Record a real run of four questions and publish it as a static page on GitHub
Pages. The interactive app runs locally or in Docker.
**Why:** A demo that is always online and loads instantly is better for a reader than a live app
that takes a minute to wake up. The recording shows the date and commit and is not edited.
**Result:** Live at https://rayhanenouri.github.io/aviation-rag/
