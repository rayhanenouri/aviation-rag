"""MCP server exposing aviation maintenance document search as tools."""

import argparse
import logging
from typing import Callable, Dict, List

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from mcp_server.retrieval import AviationRagRetriever, Retriever

MAX_TOP_K = 10
MAX_QUERY_CHARS = 1000

# stdio transport uses stdout for protocol messages, so logs must go to stderr (logging's default)
logger = logging.getLogger("aviation_rag.mcp")

INSTRUCTIONS = (
    "Search EASA airworthiness directives and the NASA C-MAPSS technical report. "
    "Call search_aviation_docs before answering aviation maintenance questions, "
    "cite source_file and page, and say so when no retrieved chunk supports the answer."
)


def build_server(load_retriever: Callable[[], Retriever] = AviationRagRetriever) -> MCPServer:
    """Create the server; the retriever factory is injected so tests run without models or index."""
    mcp = MCPServer(name="aviation-rag", instructions=INSTRUCTIONS, version="0.1.0")
    state: Dict[str, Retriever] = {}

    def retriever() -> Retriever:
        # embeddings, BM25 index and the reranker take seconds to load, so load on first call only
        if "r" not in state:
            logger.info("loading retriever")
            state["r"] = load_retriever()
        return state["r"]

    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    @mcp.tool(annotations=read_only)
    def search_aviation_docs(query: str, top_k: int = 5) -> List[dict]:
        """Search indexed aviation documents (hybrid BM25 + embeddings, Cross-Encoder reranking).

        Returns up to top_k chunks (max 10) with source_file, page, relevance score and text.
        """
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query longer than {MAX_QUERY_CHARS} characters")
        top_k = max(1, min(top_k, MAX_TOP_K))
        hits = retriever().search(query, top_k)
        logger.info("search top_k=%d hits=%d", top_k, len(hits))
        return [h.to_dict() for h in hits]

    @mcp.tool(annotations=read_only)
    def list_documents() -> List[dict]:
        """List the indexed documents and their number of chunks."""
        return [{"source_file": f, "chunks": n} for f, n in retriever().documents().items()]

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Aviation RAG MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    build_server().run(transport=args.transport)


if __name__ == "__main__":
    main()
