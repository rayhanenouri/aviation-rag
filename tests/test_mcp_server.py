"""Protocol tests: a real MCP client talks to the server in memory, with a fake retriever."""

import pytest
from mcp.client.client import Client

from mcp_server.retrieval import Hit
from mcp_server.server import build_server


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return [
            Hit(rank=i, source_file="easa_ad_a320.pdf", page=i, score=5.0 - i, text=f"chunk {i}")
            for i in range(1, top_k + 1)
        ]

    def documents(self):
        return {"easa_ad_a320.pdf": 74, "nasa_cmaps_technical_report.pdf": 146}


@pytest.fixture
def fake():
    return FakeRetriever()


@pytest.fixture
def server(fake):
    return build_server(lambda: fake)


async def test_lists_tools_as_read_only(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"search_aviation_docs", "list_documents"}
    assert all(t.annotations.read_only_hint for t in tools.values())


async def test_search_returns_citable_hits(server):
    async with Client(server) as client:
        res = await client.call_tool(
            "search_aviation_docs", {"query": "AD 2024-0038 effective date", "top_k": 3}
        )
    hits = res.structured_content["result"]
    assert [h["rank"] for h in hits] == [1, 2, 3]
    assert {"source_file", "page", "score", "text"} <= hits[0].keys()


async def test_top_k_is_clamped(server, fake):
    async with Client(server) as client:
        await client.call_tool("search_aviation_docs", {"query": "x", "top_k": 50})
        await client.call_tool("search_aviation_docs", {"query": "x", "top_k": 0})
    assert [k for _, k in fake.calls] == [10, 1]


async def test_empty_query_is_an_error(server, fake):
    async with Client(server) as client:
        res = await client.call_tool("search_aviation_docs", {"query": "   "})
    assert res.is_error
    assert fake.calls == []


async def test_list_documents(server):
    async with Client(server) as client:
        res = await client.call_tool("list_documents", {})
    assert res.structured_content["result"][0] == {"source_file": "easa_ad_a320.pdf", "chunks": 74}


async def test_retriever_loaded_lazily_and_once():
    loads = []

    def load():
        loads.append(1)
        return FakeRetriever()

    async with Client(build_server(load)) as client:
        assert loads == []
        await client.call_tool("list_documents", {})
        await client.call_tool("search_aviation_docs", {"query": "x"})
    assert loads == [1]
