"""Adapter between the MCP tools and the production HybridRetriever."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Protocol

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = REPO_ROOT / "data" / "chroma_db"


@dataclass
class Hit:
    rank: int
    source_file: str
    page: int
    score: float  # cross-encoder logit, higher means more relevant
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> List[Hit]: ...

    def documents(self) -> Dict[str, int]: ...


class AviationRagRetriever:
    """Loads the persisted ChromaDB index and wraps the same HybridRetriever the app uses."""

    def __init__(self, index_dir: Path = INDEX_DIR):
        if not index_dir.exists():
            raise FileNotFoundError(f"no index at {index_dir}, run `python ingest.py` first")
        # heavy imports (torch, chromadb) stay here so the protocol tests never load them
        from src.hybrid_retriever import HybridRetriever
        from src.vector_store import AviationVectorStore

        vs = AviationVectorStore(persist_dir=str(index_dir))
        vs.load_existing()
        self._hybrid = HybridRetriever(vs)

    def search(self, query: str, top_k: int) -> List[Hit]:
        return [
            Hit(
                rank=rank,
                source_file=doc.metadata["source_file"],
                page=int(doc.metadata["page_number"]),
                score=round(float(score), 4),
                text=doc.page_content,
            )
            for rank, (doc, score) in enumerate(self._hybrid.retrieve(query, k=top_k), 1)
        ]

    def documents(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for meta in self._hybrid.metas:
            counts[meta["source_file"]] = counts.get(meta["source_file"], 0) + 1
        return dict(sorted(counts.items()))
