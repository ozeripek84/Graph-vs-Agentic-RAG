"""The MCP server, once in the same process and once as a program that talks over stdio."""

import asyncio
import json
import sys
from dataclasses import asdict

import numpy as np
from conftest import PASSAGES
from mcp import Client, StdioServerParameters

from graph_vs_agentic_rag import graph, onnx
from graph_vs_agentic_rag.server import build_server


def use(server, work):
    async def main():
        async with Client(server) as client:
            return await work(client)

    return asyncio.run(main())


def test_tools_say_that_they_only_read(library):
    tools = use(build_server(library), lambda c: c.list_tools()).tools
    assert [t.name for t in tools] == ["search", "get_passage", "graph_neighbors"]
    for tool in tools:
        assert "Only reads, changes nothing" in " ".join(tool.description.split())
        assert tool.annotations.read_only_hint is True


def test_the_flat_agent_gets_no_graph_tool(library):
    tools = use(build_server(library, graph=False), lambda c: c.list_tools()).tools
    assert [t.name for t in tools] == ["search", "get_passage"]


def test_an_unknown_passage_is_an_error_with_a_reason(library):
    result = use(build_server(library), lambda c: c.call_tool("get_passage", {"id": "p99"}))
    assert result.is_error and "there is no passage 'p99'" in result.content[0].text


def test_over_stdio_with_the_real_embedding_model(tmp_path):
    """Starts `gva serve` on the invented corpus, as another MCP client would."""
    lines = "\n".join(json.dumps(asdict(p)) for p in PASSAGES)
    (tmp_path / "passages.jsonl").write_text(lines + "\n", encoding="utf-8")
    vectors = np.stack([onnx.embed(f"{p.title}: {p.text}") for p in PASSAGES])
    np.save(tmp_path / "vectors.npy", vectors)
    graph.save(graph.extract(PASSAGES), tmp_path / "graph.json")
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "graph_vs_agentic_rag.cli", "serve"],
        env={"GVA_DATA": str(tmp_path)},
    )

    async def work(client):
        found = await client.call_tool("search", {"query": "Who made Blue Harbour?", "k": 1})
        hit = found.structured_content["result"][0]
        text = await client.call_tool("get_passage", {"id": hit["id"]})
        linked = await client.call_tool("graph_neighbors", {"node": hit["id"], "query": "town"})
        return hit, text.structured_content, linked.structured_content["result"]

    hit, text, linked = use(server, work)
    assert hit["id"] == "p0"
    assert text["text"] == PASSAGES[0].text
    assert linked[0] == {
        "id": "p1",
        "title": "Ana Lind",
        "shared_name": "ana lind",
        "sentence": "Ana Lind grew up in Torvik.",
    }
