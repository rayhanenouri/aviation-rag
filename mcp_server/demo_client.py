"""Starts the server over stdio and calls it the way an MCP client (e.g. Claude Desktop) does.

Usage: python -m mcp_server.demo_client ["your question"]
"""

import asyncio
import os
import sys

from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters

DEFAULT_QUERY = "When was EASA AD 2024-0038 issued and when did it become effective?"


async def main(query: str) -> None:
    # pass our environment through; the SDK only forwards a safe subset by default
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server.server"], env=dict(os.environ)
    )
    async with Client(params, read_timeout_seconds=300) as client:
        print("Tools:", [t.name for t in (await client.list_tools()).tools])

        docs = (await client.call_tool("list_documents", {})).structured_content["result"]
        print(f"\nlist_documents -> {len(docs)} documents, {sum(d['chunks'] for d in docs)} chunks")

        res = await client.call_tool("search_aviation_docs", {"query": query, "top_k": 3})
        print(f"\nsearch_aviation_docs({query!r}) ->")
        for hit in res.structured_content["result"]:
            print(
                f"  #{hit['rank']} {hit['source_file']} p.{hit['page']} "
                f"(score {hit['score']:.2f}): {hit['text'][:80]!r}"
            )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUERY))
