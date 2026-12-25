"""Measure the systems on the test questions. Results go to evals/results.

uv run python evals/run.py retrieval            which passages are found; no language model
uv run python evals/run.py extraction           what a graph built by the model would cost
uv run python evals/run.py answers              answers, three runs; can be stopped and resumed

`answers` gives every model the passages that `retrieval` saved, so all models read the same texts.
Only an agent whose steps are chosen by the model searches again.

--split dev uses the development questions. With a hosted model, an estimate of the cost is printed
first, and the run starts only with --yes.
"""

import argparse
import asyncio
import json
import logging
import os
import platform
import random
import statistics
import time
from pathlib import Path

from graph_vs_agentic_rag import agent, config, data, extraction, graph, llm, score
from graph_vs_agentic_rag.agent import Trace
from graph_vs_agentic_rag.graph import Graph
from graph_vs_agentic_rag.library import Library, library
from graph_vs_agentic_rag.systems import SYSTEMS, Systems

RESULTS = Path(__file__).parent / "results"
RUNS = config.ROOT / "runs"
HERE = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
MACHINE = os.getenv("MACHINE") or HERE  # where the numbers come from
PLANNED = {"agent+model": "agent", "agent-graph+model": "agent-graph"}  # the model chooses steps


def shuffled(lib: Library, seed: int = 7) -> Library:
    """Control: every passage gets the names of another one. Same names, same number of edges per
    list, but the links mean nothing."""
    mentions = graph.load(config.DATA / "graph.json")
    lists = list(mentions.values())
    random.Random(seed).shuffle(lists)
    return Library(lib.index, Graph(lib.index, dict(zip(mentions, lists, strict=True))))


class SearchFails:
    """Control: an MCP client whose tools fail after the first search of a question."""

    def __init__(self, client) -> None:
        self.client, self.searches = client, 0

    async def list_tools(self):
        self.searches = 0
        return await self.client.list_tools()

    async def call_tool(self, name: str, arguments: dict):
        if name != "get_passage":
            self.searches += 1
            if self.searches > 1:
                name = "a tool that does not exist"
        return await self.client.call_tool(name, arguments)


def turn(items: list, number: int) -> list:
    """Another one goes first each time, so that the load of the machine hits all alike."""
    number %= len(items)
    return items[number:] + items[:number]


async def retrieval(questions: list[data.Question]) -> dict:
    lib = library()
    rows = []
    async with Systems(lib) as systems, Systems(shuffled(lib)) as wrong, Systems(lib) as off:
        off.clients = {name: SearchFails(client) for name, client in off.clients.items()}
        plan = [(name, systems, name) for name in SYSTEMS]
        plan += [("graph, links shuffled", wrong, "graph")]
        plan += [("agent-graph, links shuffled", wrong, "agent-graph")]
        plan += [
            ("agent, search off", off, "agent"),
            ("agent-graph, search off", off, "agent-graph"),
        ]
        await systems.retrieve("agent-graph", "warm up")
        for number, q in enumerate(questions):
            row = {"id": q.id, "hops": q.hops, "answerable": bool(q.answers), "systems": {}}
            for label, source, name in turn(plan, number):
                start = time.perf_counter()
                trace = await source.retrieve(name, q.text)
                row["systems"][label] = {
                    "seconds": round(time.perf_counter() - start, 3),
                    "calls": len(trace.steps),
                    "found": [p in trace.passages for p in q.support],
                    "passages": trace.passages,
                }
            row["systems"] = {label: row["systems"][label] for label, _, _ in plan}
            rows.append(row)
    build = json.loads((config.DATA / "build.json").read_text(encoding="utf-8"))
    return {"budget": agent.BUDGET, "machine": MACHINE, "build": build, "rows": rows}


def extraction_sample(size: int = 100) -> dict:
    """A graph built by the model, for a random sample of the passages. The rest is arithmetic."""
    sample = random.Random(5).sample(data.passages(), size)
    tokens_in, tokens_out, seconds, failed, usd = [], [], [], 0, 0.0
    extraction.extract(sample[0])  # load the model before the clock starts
    for passage in sample:
        start = time.perf_counter()
        found, reply = extraction.extract(passage)
        failed += found is None  # its cost counts all the same
        seconds.append(time.perf_counter() - start)
        tokens_in.append(reply.input_tokens)
        tokens_out.append(reply.output_tokens)
        usd += reply.cost_usd
    return {
        "model": config.LLM_MODEL,
        "machine": MACHINE,
        "sample": size,
        "failed": failed,
        "passages": len(data.passages()),
        "tokens_in": round(statistics.mean(tokens_in), 1),
        "tokens_out": round(statistics.mean(tokens_out), 1),
        "seconds": round(statistics.mean(seconds), 2),
        "usd": usd,
    }


def forecast(questions: int, runs: int) -> tuple[int, int, int]:
    """Calls, tokens in and tokens out of `answers`, rounded up from the local model."""
    calls = questions * runs * (len({**SYSTEMS, **PLANNED}) + 1) + questions
    steps = questions * runs * len(PLANNED) * agent.FOLLOW_UPS
    return calls + steps, calls * 1200 + steps * 1000, calls * 20 + steps * 50


async def answers(
    questions: list[data.Question],
    runs: int,
    path: Path,
    saved: dict,
    part: tuple[int, int] = (1, 1),
) -> dict:
    """saved: question id -> passages of each system. part (2, 5): the second fifth of the work."""

    def replay(q: data.Question, system: str) -> Trace:
        found = saved[q.id][system]
        return Trace(list(found["passages"]), [{}] * found["calls"], "saved search")

    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"], row["system"], row["run"]] = row
    plan = [*SYSTEMS, *PLANNED, "wrong passages", "supporting passages"]
    others = turn(questions, 1)  # the control answers from the passages of the next question
    path.parent.mkdir(exist_ok=True)
    async with Systems(library()) as systems:
        with path.open("a", encoding="utf-8") as log:
            for run in range(runs):
                for number, q in enumerate(questions):
                    if number % part[1] != part[0] - 1:
                        continue
                    for name in turn(plan, number + run):
                        if (q.id, name, run) in done or (name == "wrong passages" and run):
                            continue
                        start = time.perf_counter()
                        if name == "wrong passages":
                            trace = replay(others[number], "plain")
                        elif name == "supporting passages":  # the best that any search could do
                            trace = replay(q, "plain")
                            rest = [p for p in trace.passages if p not in q.support]
                            trace.passages = (q.support + rest)[: agent.BUDGET]
                        elif name in PLANNED:
                            choose = agent.by_model(seed=run)
                            trace = await systems.retrieve(PLANNED[name], q.text, choose)
                        else:
                            trace = replay(q, name)
                        row = {"id": q.id, "hops": q.hops, "answerable": bool(q.answers)}
                        row |= {"system": name, "run": run} | answered(systems, q, trace, run)
                        row["seconds"] = round(time.perf_counter() - start, 2)
                        done[q.id, name, run] = row
                        log.write(json.dumps(row, ensure_ascii=False) + "\n")
                        log.flush()
    order = {q.id: n for n, q in enumerate(questions)}
    rows = sorted(done.values(), key=lambda r: (r["run"], order[r["id"]], plan.index(r["system"])))
    for row in rows:
        del row["answer"]  # may quote a passage; the words stay in the log
    return {"model": config.LLM_MODEL, "machine": MACHINE, "runs": runs, "rows": rows}


def answered(systems: Systems, q: data.Question, trace: Trace, seed: int) -> dict:
    try:
        text = systems.answer(q.text, trace, seed)
    except llm.LLMError as e:
        text, trace.stopped = "", f"model error: {e}"
    return {
        "answer": text[:200],
        "exact": score.exact(text, q.answers),
        "f1": round(score.f1(text, q.answers), 3),
        "not_found": score.says_not_found(text),
        "found": [p in trace.passages for p in q.support],
        "calls": len(trace.steps),
        "stopped": trace.stopped,
        "model_calls": trace.model_calls,
        "tokens": trace.tokens_in + trace.tokens_out,
        "usd": trace.usd,
    }


def summary(rows: list[dict]) -> None:
    for system in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == system]
        asked = [r for r in mine if r["answerable"]]
        exact, f1 = (100 * statistics.mean(r[s] for r in asked) for s in ("exact", "f1"))
        made_up = [not r["not_found"] for r in mine if not r["answerable"]]
        print(
            f"{system:20} exact {exact:5.1f}%  F1 {f1:5.1f}%  "
            f"made up {sum(made_up)} of {len(made_up)}"
        )


def save(name: str, result: dict) -> None:
    """One row per line, so that a change shows up in git as a change of few lines."""
    rows = result.pop("rows", None)
    text = json.dumps(result, indent=1)
    if rows is not None:
        lines = ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
        text = text.removesuffix("\n}") + f',\n "rows": [\n{lines}\n ]\n}}'
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["retrieval", "extraction", "answers"])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--part", default="1/1", help="2/5: the second fifth of the questions")
    parser.add_argument("--yes", action="store_true", help="start a run with a paid model")
    args = parser.parse_args()
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    suffix = "" if args.split == "test" else "-dev"
    if args.what == "extraction":
        llm.confirm(args.yes, 101, *extraction.forecast(101))
        return save("extraction", extraction_sample())
    questions = data.questions(args.split)
    if args.what == "retrieval":
        return save(f"retrieval{suffix}", asyncio.run(retrieval(questions)))
    llm.confirm(args.yes, *forecast(len(questions), args.runs))
    model = config.LLM_MODEL.replace("/", "_").replace(":", "_")
    log = RUNS / f"answers-{model}{suffix}.jsonl"
    saved = json.loads((RESULTS / f"retrieval{suffix}.json").read_text(encoding="utf-8"))["rows"]
    passages = {row["id"]: row["systems"] for row in saved}
    part = tuple(int(n) for n in args.part.split("/"))
    result = asyncio.run(answers(questions, args.runs, log, passages, part))
    if part[1] > 1:
        return  # the rows are in the log; put all logs together and run again to save the result
    summary(result["rows"])
    save(f"answers-{model}{suffix}", result)


if __name__ == "__main__":
    main()
