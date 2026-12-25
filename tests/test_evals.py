"""The evaluation on the invented corpus: all four systems and the controls, without a model."""

import asyncio
import json

import pytest
import run as evals

from graph_vs_agentic_rag import config, llm, score, systems
from graph_vs_agentic_rag.agent import BUDGET
from graph_vs_agentic_rag.data import Question
from graph_vs_agentic_rag.library import library as saved_library

RIVER = "On which river is the town where the director of Blue Harbour grew up?"
QUESTIONS = [
    Question("q1", "test", RIVER, 3, ["Selk", "the River Selk"], ["p0", "p1", "p2"]),
    Question("q2", "test", "Which river is near the glass museum?", 2, ["Selk"], ["p7", "p6"]),
    Question("q3", "test", "Who dammed the Rhine?", 2, [], []),
]


@pytest.fixture(autouse=True)
def fresh(corpus):
    saved_library.cache_clear()
    yield
    saved_library.cache_clear()


def test_retrieval_measures_every_system_and_control():
    rows = asyncio.run(evals.retrieval(QUESTIONS))["rows"]
    assert [r["answerable"] for r in rows] == [True, True, False]
    first = rows[0]["systems"]
    assert list(first)[:4] == list(systems.SYSTEMS)
    assert all(len(s["passages"]) == BUDGET for r in rows for s in r["systems"].values())
    assert all(first["agent"]["found"])
    # an agent whose search fails is plain RAG
    for row in rows:
        for name in ("agent, search off", "agent-graph, search off"):
            assert row["systems"][name]["passages"] == row["systems"]["plain"]["passages"]


def passages() -> dict:
    rows = asyncio.run(evals.retrieval(QUESTIONS))["rows"]
    return {row["id"]: row["systems"] for row in rows}


def test_parts_together_are_the_whole(monkeypatch, tmp_path):
    seen = []

    def answered(systems, q, trace, seed):
        seen.append((q.id, tuple(trace.passages)))
        return {"answer": ""}

    async def retrieve(self, name, question, choose):
        return evals.Trace()

    monkeypatch.setattr(evals, "answered", answered)
    saved = passages()
    monkeypatch.setattr(systems.Systems, "retrieve", retrieve)
    whole = asyncio.run(evals.answers(QUESTIONS, 1, tmp_path / "a", saved))["rows"]
    in_one, seen[:] = sorted(seen), []
    for part in ((1, 2), (2, 2)):
        rows = asyncio.run(evals.answers(QUESTIONS, 1, tmp_path / "b", saved, part))["rows"]
    assert sorted(seen) == in_one
    assert [(r["id"], r["system"]) for r in rows] == [(r["id"], r["system"]) for r in whole]


def test_answers_are_scored_and_a_stopped_run_goes_on(monkeypatch, tmp_path):
    asked = []

    def complete(system, message, schema=None, seed=0, limit=300):
        if schema:
            return llm.Completion('{"step": "stop", "query": "", "name": ""}', 50, 5)
        asked.append(message)
        if len(asked) == 5:
            raise llm.LLMError("down")
        return llm.Completion("not found" if "Rhine" in message else "The Selk.", 100, 5)

    monkeypatch.setattr(llm, "complete", complete)
    monkeypatch.setattr(systems.Systems.__init__, "__defaults__", (complete,))
    monkeypatch.setattr(evals.agent.by_model, "__defaults__", (0, complete))
    log, saved = tmp_path / "log.jsonl", passages()
    result = asyncio.run(evals.answers(QUESTIONS, 2, log, saved))
    rows = result["rows"]
    assert len(rows) == 3 * (7 * 2 + 1)  # six systems and the ceiling twice, one control once
    assert sum(r["stopped"].startswith("model error") for r in rows) == 1
    assert all("answer" not in r for r in rows)
    assert all(all(r["found"]) for r in rows if r["system"] == "supporting passages")
    planned = [r for r in rows if r["system"] == "agent+model"]
    assert {(r["model_calls"], r["tokens"]) for r in planned} <= {(2, 160), (1, 55)}
    assert all(r["not_found"] for r in rows if r["id"] == "q3" and r["system"] != "wrong passages")

    calls = len(asked)
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
    again = asyncio.run(evals.answers(QUESTIONS, 2, log, saved))["rows"]
    assert len(again) == len(rows) and len(asked) == calls + 2


def test_a_paid_model_needs_a_yes(monkeypatch, capsys):
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_MODEL", "claude-opus-5-6")
    monkeypatch.setattr(evals.data, "questions", lambda split: QUESTIONS)
    for what in ("answers", "extraction"):
        monkeypatch.setattr("sys.argv", ["run.py", what])
        with pytest.raises(SystemExit, match="Nothing was sent"):
            evals.main()
        assert "About $" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("answer", "exact", "f1"),
    [("The Selk.", True, 1.0), ("river Selk", False, 2 / 3), ("Dorn", False, 0.0), ("", False, 0)],
)
def test_score(answer, exact, f1):
    assert score.exact(answer, ["Selk"]) is exact
    assert score.f1(answer, ["Selk"]) == pytest.approx(f1)


def test_saved_results_have_one_row_per_line(monkeypatch, tmp_path):
    monkeypatch.setattr(evals, "RESULTS", tmp_path)
    evals.save("x", {"runs": 1, "rows": [{"id": "a"}, {"id": "b"}]})
    text = (tmp_path / "x.json").read_text(encoding="utf-8")
    assert json.loads(text) == {"runs": 1, "rows": [{"id": "a"}, {"id": "b"}]}
    assert '\n{"id": "a"},\n{"id": "b"}\n' in text
