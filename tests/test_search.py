from conftest import PASSAGES

from graph_vs_agentic_rag import extraction, graph, library, llm
from graph_vs_agentic_rag.graph import Graph
from graph_vs_agentic_rag.names import names


def ids(passages):
    return [p.id for p in passages]


def test_names():
    text = "The Bank of Norway was led by Ana Lind's son. Many people liked Lind. Many left."
    assert names(text) == ["bank of norway", "ana lind", "lind"]


def test_a_word_that_only_starts_a_sentence_is_a_name_if_the_text_confirms_it():
    text = "Finland is large. People from Finland agree. Large parts are forest."
    assert names(text) == ["finland"]


def test_flat_search(library):
    assert ids(library.index.search("largest animal in the ocean", 1)) == ["p3"]


def test_neighbours_share_a_name(library):
    linked = library.graph.neighbours("p0", "where", 5)
    assert [(p.id, name) for p, name, _ in linked] == [("p1", "ana lind")]
    assert linked[0][2] == "Ana Lind grew up in Torvik."


def test_neighbours_of_a_name(library):
    linked = library.graph.neighbours("Torvik", "where", 5)
    assert sorted(p.id for p, _, _ in linked) == ["p1", "p2"]
    assert library.graph.neighbours("Atlantis", "where", 5) == []


QUESTION = "In which town did the director of Blue Harbour grow up?"


def test_graph_search_reaches_what_the_question_does_not_name(library, monkeypatch):
    monkeypatch.setattr(graph, "SIMILARITY", 0)  # the walk alone
    assert "p1" not in ids(library.index.search(QUESTION, 4))
    assert "p1" in ids(library.graph.search(QUESTION, 4))


def test_with_wrong_links_it_does_not(library, monkeypatch):
    monkeypatch.setattr(graph, "SIMILARITY", 0)
    mentions = graph.extract(PASSAGES)
    lists = list(mentions.values())
    moved = dict(zip(mentions, lists[3:] + lists[:3], strict=True))
    assert "p1" not in ids(Graph(library.index, moved).search(QUESTION, 4))


def test_every_search_returns_as_many_passages_as_asked(library):
    for source in (library.index, library.graph):
        for k in (3, 8):
            found = ids(source.search("Blue Harbour", k))
            assert len(found) == len(set(found)) == k


def test_the_graph_can_be_built_by_a_model(corpus, monkeypatch):
    """A reply that is cut off costs tokens; its passage keeps the names found by rules."""

    def complete(system, message, schema, seed, limit):
        fact = '{"subject": "Ana Lind", "relation": "grew up in", "object": "Torvik"}'
        text = '{"facts": [' + fact + ("]}" if message.startswith("Ana Lind") else "")
        return llm.Completion(text, 100, 10)

    monkeypatch.setattr(extraction.extract, "__defaults__", (complete,))
    cost = library.build("model")
    mentions = graph.load(corpus / "graph.json")
    assert (cost["graph_failed"], cost["graph_tokens"]) == (9, 1100)
    assert mentions["p1"] == ["ana lind", "torvik"]
    assert mentions["p0"] == graph.extract(PASSAGES)["p0"]
