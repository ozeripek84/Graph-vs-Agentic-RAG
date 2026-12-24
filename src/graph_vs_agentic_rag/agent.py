"""An agent that searches, reads, and searches again. It reaches the passages only over MCP.

The loop is the same for everybody. What differs is who chooses the next step: rules, which need no
model, or a language model.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from mcp import Client

from graph_vs_agentic_rag import llm
from graph_vs_agentic_rag.index import words
from graph_vs_agentic_rag.names import bare, names, norm

BUDGET = 8  # passages that go into the answer, the same for every system
FIRST = 3  # passages kept from the first search
FOLLOW_UPS = 3  # further searches or graph look-ups at most
MAX_NAMES = 6  # new names in a query that the rules write


class ToolError(Exception):
    pass


@dataclass
class Found:
    id: str
    title: str
    text: str


@dataclass
class Trace:
    passages: list[str] = field(default_factory=list)  # ids, at most BUDGET
    steps: list[dict] = field(default_factory=list)
    stopped: str = ""  # why the agent did not go on
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0

    def count(self, completion: llm.Completion) -> None:
        self.model_calls += 1
        self.tokens_in += completion.input_tokens
        self.tokens_out += completion.output_tokens
        self.usd += completion.cost_usd


@dataclass
class Move:
    tool: str  # "search", "graph_neighbors" or "stop"
    query: str = ""  # for "stop": why
    node: str = ""


async def call(client: Client, tool: str, **arguments):
    result = await client.call_tool(tool, arguments)
    if result.is_error:
        raise ToolError(result.content[0].text if result.content else tool)
    content = result.structured_content
    return content["result"] if set(content) == {"result"} else content


async def run(question: str, client: Client, choose: Callable) -> Trace:
    """Search, then follow up until the evidence is enough, nothing is new or the limit is hit."""
    trace, asked = Trace(), {("search", norm(question))}
    graph = any(t.name == "graph_neighbors" for t in (await client.list_tools()).tools)
    first = await call(client, "search", query=question, k=BUDGET)
    trace.steps.append({"tool": "search", "query": question, "found": [h["id"] for h in first]})
    read = [Found(**await call(client, "get_passage", id=h["id"])) for h in first[:FIRST]]
    trace.stopped = "step limit"
    for _ in range(FOLLOW_UPS):
        move = choose(question, read, trace, graph)
        if move.tool == "stop":
            trace.stopped = move.query
            break
        if (key := (move.tool, norm(f"{move.node} {move.query}"))) in asked:
            trace.stopped = "the same query again"
            break
        asked.add(key)
        step = {"tool": move.tool, "query": move.query} | ({"node": move.node} if move.node else {})
        trace.steps.append(step)
        try:
            hits = await call(client, k=BUDGET, **step)
        except ToolError as e:  # a failed look-up is noted; the agent goes on with what it has
            step["error"] = str(e)
            continue
        step["found"] = [h["id"] for h in hits]
        known = {f.id for f in read}
        if new := next((i for i in step["found"] if i not in known), None):
            read.append(Found(**await call(client, "get_passage", id=new)))
    kept = [f.id for f in read]
    trace.passages = (kept + [h["id"] for h in first if h["id"] not in kept])[:BUDGET]
    return trace


# --- the next step by rules ----------------------------------------------------------------------


def unexplained(question: str, read: list[Found]) -> list[str]:
    """Words of the question that no passage has, by their beginnings: "acted" finds "actor"."""
    have = {w[:4] for f in read for w in words(f"{f.title} {f.text}")}
    return [w for w in words(question) if w[:4] not in have]


def by_rules(question: str, read: list[Found], trace: Trace, graph: bool) -> Move:
    """Follow up on the best passages in turn: ask for the names that a passage adds, together with
    the words of the question that it does not explain. With a graph, every second step takes the
    neighbours of the passage instead."""
    turn = len(trace.steps) - 1
    if not unexplained(question, read):
        return Move("stop", "enough evidence")
    if turn >= len(read):
        return Move("stop", "nothing left to follow")
    passage = read[turn]
    if graph and turn % 2:
        return Move("graph_neighbors", question, passage.id)
    known = norm(question)
    new = [n for n in names(passage.text) if n not in known][:MAX_NAMES]
    inside = set(words(f"{passage.title} {passage.text}"))
    rest = [w for w in words(question) if w not in inside]
    return Move("search", " ".join([bare(passage.title), *new, *rest]))


# --- the next step by a language model ------------------------------------------------------------

SYSTEM = """You collect passages to answer a question. The question is a chain: one fact leads to \
the next. Read the passages found so far. Then choose one step:
- "search": find passages about the next missing fact. The query is short and has the real name \
from a passage in it, not a description.{graph}
- "stop": the passages contain every fact that is needed.

Example. Question: Where was the director of the film Blue Harbour born?
A passage says: Blue Harbour is a 1994 film directed by Ana Lind.
The next missing fact is the birthplace of Ana Lind.
{{"step": "search", "query": "Ana Lind born"{name}}}"""
GRAPH = """
- "graph": list the passages that contain a name. Put the name from a passage into "name" and the \
missing fact into "query"."""


def by_model(seed: int = 0, complete: Callable = llm.complete) -> Callable:
    def choose(question: str, read: list[Found], trace: Trace, graph: bool) -> Move:
        steps = ["search", "graph", "stop"] if graph else ["search", "stop"]
        fields = {"step": {"type": "string", "enum": steps}, "query": {"type": "string"}}
        if graph:
            fields["name"] = {"type": "string"}
        schema = {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }
        passages = "\n\n".join(f"{f.title}: {f.text}" for f in read)
        asked = "\n".join(f"- {s['query']}" for s in trace.steps)
        message = f"Passages:\n\n{passages}\n\nAlready searched:\n{asked}\n\nQuestion: {question}"
        try:
            system = SYSTEM.format(
                graph=GRAPH if graph else "", name=', "name": ""' if graph else ""
            )
            reply = complete(system, message, schema, seed)
            trace.count(reply)
            answer = json.loads(reply.text)
            step, query = answer["step"], str(answer["query"]).strip()
        except (llm.LLMError, json.JSONDecodeError, KeyError, TypeError):
            return Move("stop", "the model failed")
        if step == "stop":
            return Move("stop", "enough evidence")
        if step == "graph":
            return Move("graph_neighbors", query or question, str(answer.get("name", "")))
        return Move("search", query) if query else Move("stop", "the model wrote no query")

    return choose
