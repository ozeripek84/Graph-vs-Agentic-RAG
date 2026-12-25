"""Write the tables of the README from evals/results. --check fails if they are out of date.

uv run python evals/readme_tables.py [--check]
"""

import json
import re
import sys
from math import comb
from pathlib import Path

import numpy as np

from graph_vs_agentic_rag.agent import FOLLOW_UPS
from graph_vs_agentic_rag.systems import SYSTEMS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
ANSWERS = "answers-qwen2.5_0.5b"
PLANNED = {
    "agent+model": "Agent, search; the model plans",
    "agent-graph+model": "Agent, search and graph; the model plans",
}
HOPS = (2, 3, 4)


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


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


def found(system: str, hops: int = 0) -> np.ndarray:
    """Share of the supporting passages that a system found, for each answerable question."""
    rows = [r for r in load("retrieval")["rows"] if r["answerable"] and hops in (0, r["hops"])]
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
        f"in {sum(not all(f) for f in early)} of these a supporting passage was still missing."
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
    result = load(ANSWERS)
    right = [r for r in result["rows"] if r["answerable"] and r["run"] == 0]
    score = {
        s: np.mean([r["exact"] for r in right if r["system"] == s])
        for s in ("plain", "wrong passages")
    }
    return (
        table(head, rows)
        + "\n\nIf plain RAG gets the passages of another question, its exact answers fall from "
        f"{100 * score['plain']:.1f}% to {100 * score['wrong passages']:.1f}%."
    )


# --- answers of the small model ---


def runs(system: str, field: str, hops: int = 0, answerable: bool = True) -> np.ndarray:
    """One row per run, one column per question."""
    result = load(ANSWERS)
    rows = [
        r
        for r in result["rows"]
        if r["system"] == system and r["answerable"] == answerable and hops in (0, r["hops"])
    ]
    return np.array([[r[field] for r in rows if r["run"] == n] for n in range(result["runs"])])


def spread(system: str, field: str) -> str:
    each = 100 * runs(system, field).mean(axis=1)
    return f"{each.mean():.1f} ({each.min():.1f}–{each.max():.1f})"


def answers() -> str:
    rows = []
    ceiling = {"supporting passages": "*All supporting passages given, no search needed*"}
    for system, name in (SYSTEMS | PLANNED | ceiling).items():
        made_up = (1 - runs(system, "not_found", answerable=False)).sum(axis=1)
        change = (runs(system, "exact").mean(axis=0) - runs("plain", "exact").mean(axis=0)) * 1.0
        rows.append(
            [
                name,
                spread(system, "exact"),
                *(f"{100 * runs(system, 'exact', h).mean():.1f}" for h in HOPS),
                "" if system == "plain" else points(change),
                spread(system, "f1"),
                f"{made_up.mean():.0f} of {runs(system, 'exact', answerable=False).shape[1]}",
            ]
        )
    head = [
        "Exact answers in %",
        "Mean of three runs (lowest–highest)",
        *(f"{h} hops" for h in HOPS),
        "Against plain RAG [95% interval]",
        "Word overlap (F1)",
        "Made-up answers to questions without one",
    ]
    best = 100 * runs("supporting passages", "exact").mean()
    dev = [r for r in load(f"{ANSWERS}-dev")["rows"] if r["answerable"]]
    plain, given = (
        100 * np.mean([r["exact"] for r in dev if r["system"] == s])
        for s in ("plain", "supporting passages")
    )
    return (
        table(head, rows)
        + "\n\nThe reader is the bottleneck, not the search: with every supporting passage in the "
        f"prompt, this model still gets only {best:.1f}% exactly right (a row that was added after "
        "the test, to explain the low scores). None of the systems differs from plain RAG by more "
        "than chance, so this table does not rank them. The model did better on the development "
        f"questions ({plain:.1f}% with plain RAG, {given:.1f}% with all supporting passages). The "
        "same code gave the same scores there again after the test, so the test questions are "
        "harder for it."
    )


# --- cost ---


def mean_cost(system: str, field: str) -> float:
    rows = [r[field] for r in load(ANSWERS)["rows"] if r["system"] == system]
    return float(np.mean(rows))


def cost() -> str:
    rows = [
        [
            name,
            f"{mean_cost(system, 'model_calls'):.1f}",
            f"{mean_cost(system, 'tokens'):,.0f}",
            f"{mean_cost(system, 'calls'):.1f}",
            f"{mean_cost(system, 'seconds'):.1f} s",
            f"${mean_cost(system, 'usd'):.2f}",
        ]
        for system, name in (SYSTEMS | PLANNED).items()
    ]
    head = ["Per question", "Model calls", "Tokens", "Tool calls", "Time", "Price"]
    return table(head, rows)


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
    planning = mean_cost("agent+model", "tokens") - mean_cost("graph", "tokens")
    waiting = mean_cost("agent+model", "seconds") - mean_cost("graph", "seconds")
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
            f"{percent(found('graph', 2).mean())} and {percent(found('agent', 2).mean())} "
            f"against {percent(found('plain', 2).mean())}",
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
            f"{both('agent-graph', 'agent')} with and without it",
        ],
        [
            "The texts change often, or only a model can extract the facts",
            "Agent",
            f"nothing to rebuild; a graph by the model costs {tokens / 1e6:.1f} million tokens",
        ],
        [
            "Only a very small model can plan the steps",
            "Fixed rules for the steps, or GraphRAG",
            f"passages found: {percent(planned_recall('agent+model'))} with the model as planner, "
            f"{percent(found('agent').mean())} with rules",
        ],
    ]
    lines = [["Situation", "Take", "Measured here"], ["---"] * 3, *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def planned_recall(system: str) -> float:
    rows = [r for r in load(ANSWERS)["rows"] if r["system"] == system and r["answerable"]]
    return float(np.mean([np.mean(r["found"]) for r in rows]))


TABLES = (evidence, differences, controls, answers, cost, setup, payoff, choice)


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
