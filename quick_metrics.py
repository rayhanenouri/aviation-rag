from src.vector_store import AviationVectorStore
from src.rag_pipeline import AviationRAG
vs = AviationVectorStore(); vs.load_existing(); rag = AviationRAG(vs)

tests = [("What aircraft types are affected by EASA AD 2024-0038?", "easa_ad_a320.pdf"),
 ("What is the compliance time for the first galley inspection?", "easa_ad_a320.pdf"),
 ("Which engines does EASA AD 2026-0161 apply to?", "EASA_AD_2026-0161_2.pdf"),
 ("What inspection method is required for LPT rear frame locations C1 and C2?", "EASA_AD_2026-0161_2.pdf"),
 ("What software must be upgraded on Falcon 7X aeroplanes?", "EASA_AD_2026-0145R1_1.pdf"),
 ("What occurrence led to the Falcon 7X inboard slat AD?", "EASA_AD_2026-0145R1_1.pdf"),
 ("Who holds the STC for the A330 passenger to freighter conversion?", "EASA_AD_2026-0135_1.pdf"),
 ("What is the repetitive inspection interval for A330 freighter rear fuselage?", "EASA_AD_2026-0135_1.pdf"),
 ("Which C-MAPSS dataset is most used and why?", "nasa_cmaps_technical_report.pdf"),
 ("How many fault modes does C-MAPSS dataset 4 have?", "nasa_cmaps_technical_report.pdf")]
hits = sum(any(d.metadata["source_file"] == f for d, _ in vs.similarity_search_with_score(q, k=5)) for q, f in tests)
print(f"Hit rate@5: {hits}/{len(tests)}")

oos = ["What is the weather in Hamburg tomorrow?", "Who won the last World Cup?",
 "What is the price of a Boeing 787?", "How do I cook pasta?", "What is the A350 fuel capacity?"]
refused = sum("don't have that information" in rag.query(q)["answer"].lower() for q in oos)
print(f"Refusal rate: {refused}/{len(oos)}")