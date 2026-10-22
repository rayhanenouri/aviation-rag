import time
from src.vector_store import AviationVectorStore
from src.rag_pipeline import AviationRAG

vs = AviationVectorStore(); vs.load_existing()
rag = AviationRAG(vs)
for q in ["What aircraft are affected by EASA AD 2024-0038?", "What is the C-MAPSS dataset?", "What is the compliance time for EASA AD 2026-0135?"]:
    start = time.perf_counter(); rag.query(q)
    print(f"{time.perf_counter() - start:.2f} s")