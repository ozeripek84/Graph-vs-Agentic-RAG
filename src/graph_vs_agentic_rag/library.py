"""Everything that is built once: the flat index and the graph, with time and size of each."""

import json
import time
from functools import lru_cache

import numpy as np

from graph_vs_agentic_rag import config, data, graph
from graph_vs_agentic_rag.data import Passage
from graph_vs_agentic_rag.graph import Graph
from graph_vs_agentic_rag.index import Index


class Library:
    def __init__(self, index: Index, graph: Graph) -> None:
        self.index, self.graph = index, graph

    def passage(self, passage_id: str) -> Passage:
        return self.index.passages[self.index.number[passage_id]]


def build() -> dict:
    """Build index and graph from the downloaded passages. Returns the cost of each."""
    passages = data.passages()
    start = time.perf_counter()
    index = Index(passages)
    np.save(config.DATA / "vectors.npy", index.vectors)
    built = time.perf_counter()
    graph.save(graph.extract(passages), config.DATA / "graph.json")
    net = Graph(index, graph.load(config.DATA / "graph.json")).net
    done = time.perf_counter()
    names = sum(n.startswith("name:") for n in net)
    cost = {
        "passages": len(passages),
        "index_seconds": round(built - start, 1),
        "index_bytes": (config.DATA / "vectors.npy").stat().st_size,
        "graph_seconds": round(done - built, 1),
        "graph_bytes": (config.DATA / "graph.json").stat().st_size,
        "graph_names": names,
        "graph_edges": net.number_of_edges(),
        "graph_tokens": 0,
    }
    (config.DATA / "build.json").write_text(json.dumps(cost, indent=1) + "\n", encoding="utf-8")
    return cost


@lru_cache(maxsize=1)
def library() -> Library:
    passages = data.passages()
    path = config.DATA / "vectors.npy"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `uv run gva setup` first.")
    index = Index(passages, np.load(path))
    return Library(index, Graph(index, graph.load(config.DATA / "graph.json")))
