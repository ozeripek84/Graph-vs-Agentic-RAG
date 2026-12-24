import asyncio
import json

import pytest
from mcp import Client

from graph_vs_agentic_rag import agent, llm
from graph_vs_agentic_rag.agent import Move
from graph_vs_agentic_rag.server import build_server
from graph_vs_agentic_rag.systems import SYSTEMS, Systems

QUESTION = "On which river is the town where the director of Blue Harbour grew up?"


def run(library, choose, question=QUESTION, graph=True, client=None):
    async def main():
        async with Client(build_server(library, graph=graph)) as c:
            return await agent.run(question, client(c) if client else c, choose)

    return asyncio.run(main())


def script(*moves):
    """Somebody who has decided all steps in advance."""
    left = list(moves)
    return lambda question, read, trace, graph: left.pop(0)


def test_rules_ask_for_the_names_that_a_passage_adds(library):
    trace = run(library, agent.by_rules, graph=False)
    assert trace.steps[0]["query"] == QUESTION
    follow_up = trace.steps[1]["query"]
    assert "ana lind" in follow_up and "river" in follow_up
    assert "harbour" not in follow_up.replace("Blue Harbour", "")  # explained by the passage


def test_rules_use_the_graph_only_if_there_is_one(library):
    never_explained = "Which spire stands in the town of the director of Blue Harbour?"
    for graph, tools in ((True, {"search", "graph_neighbors"}), (False, {"search"})):
        trace = run(library, agent.by_rules, never_explained, graph)
        assert {s["tool"] for s in trace.steps} == tools


def test_enough_evidence_stops_the_search(library):
    trace = run(library, agent.by_rules, question="Is the blue whale the largest animal?")
    assert (len(trace.steps), trace.stopped) == (1, "enough evidence")


def test_step_limit(library):
    trace = run(library, script(*[Move("search", f"query {n}") for n in range(9)]))
    assert (len(trace.steps), trace.stopped) == (1 + agent.FOLLOW_UPS, "step limit")


def test_the_same_query_is_not_sent_twice(library):
    trace = run(library, script(Move("search", "Torvik"), Move("search", " torvik ")))
    assert (len(trace.steps), trace.stopped) == (2, "the same query again")
    trace = run(library, script(Move("search", QUESTION)))
    assert (len(trace.steps), trace.stopped) == (1, "the same query again")


def test_the_budget_holds_and_no_passage_comes_twice(library):
    for choose in (agent.by_rules, script(*[Move("search", w) for w in ("crane", "Dorn", "film")])):
        found = run(library, choose).passages
        assert len(found) == len(set(found)) == agent.BUDGET


def test_a_failing_tool_is_noted_and_the_first_search_remains(library):
    import run as evals

    trace = run(library, agent.by_rules, client=evals.SearchFails)
    assert all("error" in s for s in trace.steps[1:]) and len(trace.steps) > 1
    assert trace.passages == [p.id for p in library.index.search(QUESTION, agent.BUDGET)]


# --- a language model chooses the steps ---


def model(*replies):
    left, seen = list(replies), []

    def complete(system, message, schema=None, seed=0, limit=300):
        seen.append((system, message, schema))
        reply = left.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return llm.Completion(reply if isinstance(reply, str) else json.dumps(reply), 100, 10)

    complete.seen = seen
    return complete


def test_the_model_can_search_use_the_graph_and_stop(library):
    complete = model(
        {"step": "graph", "query": "grew up", "name": "Ana Lind"},
        {"step": "search", "query": "Torvik river", "name": ""},
        {"step": "stop", "query": "", "name": ""},
    )
    trace = run(library, agent.by_model(complete=complete))
    assert [s["tool"] for s in trace.steps] == ["search", "graph_neighbors", "search"]
    assert {"p0", "p1", "p2"} <= set(trace.passages[:5])
    assert (trace.stopped, trace.model_calls) == ("enough evidence", 3)
    assert (trace.tokens_in, trace.tokens_out) == (300, 30)
    assert "- Torvik river" in complete.seen[2][1]  # it sees what was searched


def test_the_model_is_not_offered_a_graph_that_is_not_there(library):
    complete = model({"step": "stop", "query": ""})
    run(library, agent.by_model(complete=complete), graph=False)
    system, _, schema = complete.seen[0]
    assert "graph" not in system and schema["properties"]["step"]["enum"] == ["search", "stop"]


@pytest.mark.parametrize("reply", ["no json", {"query": "x"}, llm.LLMError("down")])
def test_a_model_that_fails_ends_the_search_not_the_run(library, reply):
    trace = run(library, agent.by_model(complete=model(reply)))
    assert (len(trace.steps), trace.stopped) == (1, "the model failed")
    assert len(trace.passages) == agent.BUDGET


# --- the four systems ---


def test_all_systems_answer_with_the_same_prompt_and_budget(library):
    complete = model(*["Selk"] * 4)

    async def main():
        async with Systems(library, complete) as systems:
            for name in SYSTEMS:
                trace = await systems.retrieve(name, QUESTION)
                assert len(trace.passages) == agent.BUDGET
                assert systems.answer(QUESTION, trace) == "Selk"
                assert trace.tokens_in == 100

    asyncio.run(main())
    assert len({system for system, _, _ in complete.seen}) == 1
    assert all(message.endswith(f"Question: {QUESTION}") for _, message, _ in complete.seen)
