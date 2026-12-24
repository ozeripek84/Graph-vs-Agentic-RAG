"""The four systems. Each picks at most BUDGET passages; the same prompt and model then answer."""

import time
from collections.abc import Callable
from contextlib import AsyncExitStack

from mcp import Client

from graph_vs_agentic_rag import agent, llm
from graph_vs_agentic_rag.agent import BUDGET, Trace
from graph_vs_agentic_rag.library import Library
from graph_vs_agentic_rag.server import build_server

SYSTEMS = {
    "plain": "Plain RAG, one search",
    "graph": "GraphRAG, one search",
    "agent": "Agent, search",
    "agent-graph": "Agent, search and graph",
}
NOT_FOUND = "not found"
ANSWER = f"""Answer the question from the passages. Reply with the answer only: a name, a date, a \
number or a few words. No sentence. If the passages do not contain the answer, reply: {NOT_FOUND}"""


class Systems:
    """Keeps one MCP connection for each agent. Use it with `async with`."""

    def __init__(self, library: Library, complete: Callable = llm.complete) -> None:
        self.library, self.complete = library, complete

    async def __aenter__(self) -> "Systems":
        self._open = AsyncExitStack()
        self.clients = {}
        for name, graph in (("agent", False), ("agent-graph", True)):
            server = build_server(self.library, graph=graph)
            self.clients[name] = await self._open.enter_async_context(Client(server))
        return self

    async def __aexit__(self, *error) -> None:
        await self._open.aclose()

    async def retrieve(self, name: str, question: str, choose: Callable = agent.by_rules) -> Trace:
        if name in self.clients:
            return await agent.run(question, self.clients[name], choose)
        source = self.library.graph if name == "graph" else self.library.index
        found = [p.id for p in source.search(question, BUDGET)]
        tool = "graph search" if name == "graph" else "search"
        return Trace(found, [{"tool": tool, "query": question, "found": found}], "one search")

    def answer(self, question: str, trace: Trace, seed: int = 0) -> str:
        """The answer in the model's words; its tokens are added to the trace."""
        passages = [self.library.passage(i) for i in trace.passages]
        listed = "\n\n".join(f"{p.title}: {p.text}" for p in passages)
        message = f"Passages:\n\n{listed}\n\nQuestion: {question}"
        reply = self.complete(ANSWER, message, None, seed)
        trace.count(reply)
        return reply.text.strip()


async def ask(systems: Systems, name: str, question: str, choose: Callable = agent.by_rules):
    start = time.perf_counter()
    trace = await systems.retrieve(name, question, choose)
    answer = systems.answer(question, trace)
    return answer, trace, time.perf_counter() - start
