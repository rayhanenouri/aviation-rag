"""The guided-tour questions, shared by the live app and the recorded static demo."""

TOUR = [
    {
        "title": "1. Exact identifier lookup",
        "question": "Which AD did EASA AD 2026-0145 supersede?",
        "why": "Directives are referenced by identifiers like 2022-0161-E. Embeddings blur such "
        "strings; the BM25 half of the hybrid retriever matches them exactly.",
    },
    {
        "title": "2. A fact inside a table",
        "question": "How many fault modes, operating conditions and train units does C-MAPSS "
        "dataset 1 have?",
        "why": "The answer sits in a table of a 30-page NASA report. The retriever has to find "
        "the right page, and the answer has to cite it.",
    },
    {
        "title": "3. Dense vs hybrid retrieval, side by side",
        "question": "Which aeroplanes are Group 4 in AD 2026-0135?",
        "why": "The ablation in the README in one example: embeddings alone miss the right page "
        "in the top 5; hybrid retrieval with reranking ranks it first.",
        "compare": True,
    },
    {
        "title": "4. A question the documents cannot answer",
        "question": "What is the inspection interval for the Boeing 787 main battery?",
        "why": "It sounds in scope, but no indexed document covers it. A maintenance assistant "
        "must say so instead of inventing an interval.",
    },
]
