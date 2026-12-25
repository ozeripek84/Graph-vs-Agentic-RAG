"""Write the tables of the README from evals/results. --check fails if they are out of date.

uv run python evals/readme_tables.py [--check]
"""

import json
import re
import sys
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from graph_vs_agentic_rag.agent import FOLLOW_UPS
from graph_vs_agentic_rag.systems import SYSTEMS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
SMALL, BIG = "qwen2.5:0.5b", "qwen3.5:4b"
SIZES = ("4B", "0.5B")
PLANNED = {
    "agent+model": "Agent, search; the model plans",
    "agent-graph+model": "Agent, search and graph; the model plans",
}
CEILING = {"supporting passages": "*All supporting passages given, no search needed*"}
HOPS = (2, 3, 4)


@lru_cache
def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def answers_of(model: str, split: str = "") -> dict:
    return load(f"answers-{model.replace(':', '_')}{split}")


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def points(values: np.ndarray) -> str:
    """Mean difference per question in percentage points, with a 95% bootstrap interval."""
    draws = np.random.default_rng(0).integers(0, len(values), (10_000, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    mean, low, high = (round(100 * float(x), 1) + 0.0 for x in (values.mean(), low, high))
    return f"{mean:+.1f} [{low:+.1f}, {high:+.1f}]"  # + 0.0 turns -0.0 into 0.0


def exact_test(a: int, b: int) -> str:
    """Exact sign test on the questions that only one of two systems gets."""
    n = a + b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2**n) if n else 1.0
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


# --- which passages are found ---


def found(system: str, hops: int = 0, file: str = "retrieval") -> np.ndarray:
    """Share of the supporting passages that a system found, for each answerable question."""
    rows = [r for r in load(file)["rows"] if r["answerable"] and hops in (0, r["hops"])]
    return np.array([np.mean(r["systems"][system]["found"]) for r in rows])


def per_question(system: str, field: str) -> float:
    return float(np.mean([r["systems"][system][field] for r in load("retrieval")["rows"]]))


def recall_row(name: str, system: str) -> list:
    values = found(system)
    return [
        name,
        f"**{percent(values.mean())}**",
        *(percent(found(system, h).mean()) for h in HOPS),
        f"{(values == 1).sum()} of {len(values)}",
    ]


def evidence() -> str:
    rows = [
        [
            *recall_row(name, system),
            f"{per_question(system, 'calls'):.1f}",
            f"{1000 * per_question(system, 'seconds'):.0f} ms",
        ]
        for system, name in SYSTEMS.items()
    ]
    counts = [len(found("plain", h)) for h in HOPS]
    head = [
        "Supporting passages found",
        f"All {sum(counts)} questions",
        *(f"{h} hops ({n})" for h, n in zip(HOPS, counts, strict=True)),
        "Questions with all of them",
        "Tool calls",
        "Search time",
    ]
    return table(head, rows)


COMPARED = [
    ("GraphRAG against plain RAG", "graph", "plain"),
    ("Agent against plain RAG", "agent", "plain"),
    ("Agent against GraphRAG", "agent", "graph"),
    ("Agent with graph against agent without", "agent-graph", "agent"),
]


def differences() -> str:
    rows = []
    for name, a, b in COMPARED:
        only_a = int(((found(a) == 1) & (found(b) < 1)).sum())
        only_b = int(((found(b) == 1) & (found(a) < 1)).sum())
        rows.append(
            [
                name,
                points(found(a) - found(b)),
                *(points(found(a, h) - found(b, h)) for h in HOPS),
                f"{only_a} : {only_b}, {exact_test(only_a, only_b)}",
            ]
        )
    head = [
        "Difference in points [95% interval]",
        "All questions",
        *(f"{h} hops" for h in HOPS),
        "All passages found by only one of them",
    ]
    asked = [r["systems"] for r in load("retrieval")["rows"] if r["answerable"]]
    without, with_graph = ([s[name] for s in asked] for name in ("agent", "agent-graph"))
    pairs = list(zip(without, with_graph, strict=True))
    changed = sum(set(a["passages"]) != set(b["passages"]) for a, b in pairs)
    helped = sum(sum(b["found"]) > sum(a["found"]) for a, b in pairs)
    hurt = sum(sum(b["found"]) < sum(a["found"]) for a, b in pairs)
    early = [a["found"] for a in without if a["calls"] <= FOLLOW_UPS]
    return (
        table(head, rows)
        + f"\n\nThe graph tool changed the passages of the agent in {changed} of {len(pairs)} "
        f"questions. It found more supporting passages in {helped} of them and fewer in {hurt}.\n"
        f"The agent without the graph stopped before its step limit in {len(early)} questions, and "
        f"in {sum(not all(f) for f in early)} of these a supporting passage was still missing.\n\n"
        f"{elsewhere()}"
    )


def elsewhere() -> str:
    """The same measurement on another processor."""
    here, there = (load(f)["rows"] for f in ("retrieval", "retrieval-x64"))
    pairs = [
        (a["systems"][s], b["systems"][s])
        for a, b in zip(here, there, strict=True)
        for s in a["systems"]
    ]
    lists = sum(set(a["passages"]) != set(b["passages"]) for a, b in pairs)
    changed = sum(a["found"] != b["found"] for a, b in pairs)
    shares = ", ".join(percent(found(s, file="retrieval-x64").mean()) for s in SYSTEMS)
    return (
        f"Measured on: {load('retrieval')['machine']}. The 8-bit embedding model gives slightly "
        "different numbers on another kind of processor. On a GitHub machine (x64), "
        f"{lists:,} of {len(pairs):,} searches brought at least one other passage, but only "
        f"{changed} changed which supporting passages were found. The four systems found "
        f"{shares} there, in the order of the table."
    )


def controls() -> str:
    pairs = [
        ("GraphRAG", "graph", "graph, links shuffled", "links of the graph shuffled"),
        ("Agent with graph", "agent-graph", "agent-graph, links shuffled", "links shuffled"),
        ("Agent", "agent", "agent, search off", "its tools fail after the first search"),
        ("Agent with graph", "agent-graph", "agent-graph, search off", "its tools fail"),
    ]
    rows = []
    for name, system, control, what in pairs:
        rows.append(
            [
                f"{name}: {what}",
                percent(found(system).mean()),
                percent(found(control).mean()),
                points(found(control) - found(system)),
                points(found(control) - found("plain")),
            ]
        )
    head = ["Control", "Before", "After", "Change in points", "Against plain RAG"]
    lines = [
        f"{100 * runs(model, 'plain', 'exact')[0].mean():.1f}% to "
        f"{100 * runs(model, 'wrong passages', 'exact')[0].mean():.1f}% with `{model}`"
        for model in (BIG, SMALL)
    ]
    return (
        table(head, rows)
        + "\n\nIf plain RAG gets the passages of another question, its exact answers fall from "
        + " and from ".join(lines)
        + "."
    )


# --- answers ---


def runs(
    model: str, system: str, field: str, hops: int = 0, answerable: bool = True, split: str = ""
) -> np.ndarray:
    """One row per run, one column per question."""
    result = answers_of(model, split)
    rows = [
        r
        for r in result["rows"]
        if r["system"] == system and r["answerable"] == answerable and hops in (0, r["hops"])
    ]
    each = [[r[field] for r in rows if r["run"] == n] for n in range(result["runs"])]
    return np.array([run for run in each if run])


def spread(model: str, system: str, field: str) -> str:
    each = 100 * runs(model, system, field).mean(axis=1)
    return f"{each.mean():.1f} ({each.min():.1f}–{each.max():.1f})"


def answer_table(model: str) -> str:
    rows = []
    plain = runs(model, "plain", "exact").mean(axis=0)
    unanswered = runs(model, "plain", "exact", answerable=False).shape[1]
    for system, name in (SYSTEMS | PLANNED | CEILING).items():
        made_up = (1 - runs(model, system, "not_found", answerable=False)).sum(axis=1)
        exact = runs(model, system, "exact")
        rows.append(
            [
                name,
                spread(model, system, "exact"),
                *(f"{100 * runs(model, system, 'exact', h).mean():.1f}" for h in HOPS),
                "" if system == "plain" else points(exact.mean(axis=0) - plain),
                spread(model, system, "f1"),
                f"{made_up.mean():.0f} of {unanswered}",
            ]
        )
    head = [
        f"Exact answers in %, `{model}`",
        "Mean of three runs (lowest–highest)",
        *(f"{h} hops" for h in HOPS),
        "Against plain RAG [95% interval]",
        "Word overlap (F1)",
        "Made-up answers to questions without one",
    ]
    return table(head, rows)


def gain(a: str, b: str, hops: int = 0, model: str = BIG) -> str:
    """Exact answers of a minus b, in points."""
    one, other = (runs(model, s, "exact", hops).mean(axis=0) for s in (a, b))
    return points(one - other)


def exact(system: str, hops: int = 0, model: str = BIG) -> str:
    return percent(runs(model, system, "exact", hops).mean())


def answers() -> str:
    return (
        answer_table(BIG)
        + "\n\nWith this model, better passages do become better answers. For two hops, GraphRAG "
        f"gains {gain('graph', 'plain', 2)} points on plain RAG and the agent "
        f"{gain('agent', 'plain', 2)}. Over all questions only agents are ahead by more than "
        "chance, and not each of them; "
        f"for three hops, GraphRAG is rather behind: {gain('graph', 'plain', 3)}.\n\n"
        "Adding the graph to the agent that follows rules changes "
        f"{gain('agent-graph', 'agent')} points. If the model plans the steps, the graph tool "
        f"brings {gain('agent-graph+model', 'agent+model')} points, and "
        f"{gain('agent-graph+model', 'agent+model', 2)} for two hops. That is a hint, not a "
        "result: it is one of many comparisons, and overall the planning model is not better than the "
        "rules.\n\n"
        "The last row shows what is left to gain: with all supporting passages in the prompt the "
        f"model gets {exact('supporting passages', 3)} right for three hops and "
        f"{exact('supporting passages', 4)} for four, where the best system reaches "
        f"{best(3)} and {best(4)}. For long chains, the search is still the bottleneck."
    )


def best(hops: int) -> str:
    return max((exact(s, hops) for s in SYSTEMS | PLANNED), key=lambda x: int(x[:-1]))


def answers_small() -> str:
    best = 100 * runs(SMALL, "supporting passages", "exact").mean()
    plain, given = (
        100 * runs(SMALL, s, "exact", split="-dev").mean() for s in ("plain", "supporting passages")
    )
    return (
        answer_table(SMALL)
        + "\n\nWith every supporting passage in the prompt, this model still gets only "
        f"{best:.1f}% exactly right (a row that was added after the test, to explain the low "
        "scores). None of the systems differs from plain RAG by more than chance, so this table "
        "does not rank them. The model did better on the development questions "
        f"({plain:.1f}% with plain RAG, {given:.1f}% with all supporting passages). The same code "
        "gave the same scores there again after the test, so the test questions are harder for it."
    )


# --- cost ---


def mean_cost(model: str, system: str, field: str) -> float:
    rows = [r[field] for r in answers_of(model)["rows"] if r["system"] == system]
    return float(np.mean(rows))


def cost() -> str:
    rows = [
        [name]
        + [
            f"{mean_cost(model, system, field):{form}}{unit}"
            for field, form, unit in (
                ("model_calls", ".1f", ""),
                ("tokens", ",.0f", ""),
                ("seconds", ".1f", " s"),
            )
            for model in (BIG, SMALL)
        ]
        for system, name in (SYSTEMS | PLANNED).items()
    ]
    head = ["Per question"]
    head += [f"{what}, {size}" for what in ("Model calls", "Tokens", "Time") for size in SIZES]
    places = " and ".join(f"`{m}` on: {answers_of(m)['machine']}" for m in (BIG, SMALL))
    return table(head, rows) + f"\n\nMeasured with {places}. No system cost any money."


def by_model() -> tuple[float, float]:
    """Tokens and hours to build the graph with the model: the sample, scaled to all passages."""
    e = load("extraction")
    return (e["tokens_in"] + e["tokens_out"]) * e["passages"], e["seconds"] * e["passages"] / 3600


def setup() -> str:
    b, e = load("retrieval")["build"], load("extraction")
    tokens, hours = by_model()
    rows = [
        ["Flat index, needed by all", f"{b['index_seconds']:.0f} s", "0", megabytes(b, "index")],
        ["Graph, names found by rules", f"{b['graph_seconds']:.0f} s", "0", megabytes(b, "graph")],
        [
            f"Graph, facts extracted by `{e['model']}`, projected",
            f"{hours:.1f} hours",
            f"{tokens / 1e6:.1f} million",
            "not built",
        ],
    ]
    return (
        table(["Built once", "Time", "Tokens", "Size"], rows)
        + f"\n\nThe last row is a sample of {e['sample']} passages scaled to {e['passages']:,}. In "
        f"{e['failed']} of the {e['sample']} the model did not return usable facts."
    )


def megabytes(build: dict, part: str) -> str:
    return f"{build[part + '_bytes'] / 1e6:.1f} MB"


def payoff() -> str:
    """After how many questions has a graph cost less than an agent that searches again?"""
    build = load("retrieval")["build"]
    tokens, hours = by_model()
    planning = mean_cost(SMALL, "agent+model", "tokens") - mean_cost(SMALL, "graph", "tokens")
    waiting = mean_cost(SMALL, "agent+model", "seconds") - mean_cost(SMALL, "graph", "seconds")
    faster = per_question("agent", "seconds") - per_question("graph", "seconds")

    def after(once: float, saved: float) -> str:
        return f"{np.ceil(once / saved):,.0f} questions" if saved > 0 else "never"

    rows = [
        [
            "Graph by rules, agent by rules",
            after(build["graph_seconds"], faster),
            "both use none",
        ],
        [
            "Graph by rules, agent planned by the model",
            after(build["graph_seconds"], waiting),
            after(1, planning) if planning <= 0 else "at once",
        ],
        [
            "Graph by the model, agent by rules",
            after(hours * 3600, faster),
            "never",
        ],
        [
            "Graph by the model, agent planned by the model",
            after(hours * 3600, waiting),
            after(tokens, planning),
        ],
    ]
    return table(["GraphRAG costs less than the agent", "In time after", "In tokens after"], rows)


def choice() -> str:
    def both(a: str, b: str, hops: int = 0) -> str:
        return f"{percent(found(a, hops).mean())} against {percent(found(b, hops).mean())}"

    tokens, _ = by_model()
    rows = [
        [
            "Questions join two facts",
            "GraphRAG or an agent; either is better than plain RAG",
            f"passages found: {percent(found('graph', 2).mean())} and "
            f"{percent(found('agent', 2).mean())} against {percent(found('plain', 2).mean())}; "
            f"exact answers of the 4B model: {exact('graph', 2)} and {exact('agent', 2)} "
            f"against {exact('plain', 2)}",
        ],
        [
            "Questions join three or four facts",
            "No clear difference here, so the cheapest: plain RAG",
            " · ".join(
                f"{h} hops: plain {percent(found('plain', h).mean())}, graph "
                f"{percent(found('graph', h).mean())}, agent {percent(found('agent', h).mean())}"
                for h in (3, 4)
            ),
        ],
        [
            "You already have an agent that searches again",
            "Leave the graph out",
            f"passages found: {both('agent-graph', 'agent')} without it; exact answers of the 4B "
            f"model: {exact('agent-graph')} against {exact('agent')}",
        ],
        [
            "The texts change often, or only a model can extract the facts",
            "Agent",
            f"nothing to rebuild; a graph by the model costs {tokens / 1e6:.1f} million tokens",
        ],
        [
            "A small model could plan the steps",
            "Fixed rules for the steps: no worse, and cheaper",
            f"4B model: {exact('agent+model')} exact answers against {exact('agent')} with rules, "
            f"for {mean_cost(BIG, 'agent+model', 'tokens') / mean_cost(BIG, 'agent', 'tokens'):.1f}"
            f" times the tokens; 0.5B model: {percent(planned_recall(SMALL, 'agent+model'))} of "
            f"the passages found against {percent(found('agent').mean())}",
        ],
    ]
    lines = [["Situation", "Take", "Measured here"], ["---"] * 3, *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def planned_recall(model: str, system: str) -> float:
    return float(np.mean([np.mean(f) for f in found_by_planner(model, system)]))


def found_by_planner(model: str, system: str) -> list[list[bool]]:
    rows = answers_of(model)["rows"]
    return [r["found"] for r in rows if r["system"] == system and r["answerable"]]


TABLES = (evidence, differences, controls, answers, answers_small, cost, setup, payoff, choice)


def main() -> None:
    path = ROOT / "README.md"
    old = new = path.read_text(encoding="utf-8")
    for part in TABLES:
        name = part.__name__
        pattern = rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)"
        content = part() + "\n"
        new, times = re.subn(pattern, lambda m, c=content: m[1] + c + m[2], new, flags=re.S)
        if times != 1:
            raise SystemExit(f"README.md has {times} places for the table {name!r}")
    if "--check" in sys.argv:
        if new != old:
            raise SystemExit("README.md is out of date: run `uv run python evals/readme_tables.py`")
        return print("README.md matches evals/results")
    path.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
