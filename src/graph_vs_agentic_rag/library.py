"""Everything that is built once: the flat index and the graph, with time and size of each."""

import json
import time
from functools import lru_cache

import numpy as np

from graph_vs_agentic_rag import config, data, extraction, graph, onnx
from graph_vs_agentic_rag.data import Passage
from graph_vs_agentic_rag.graph import Graph
from graph_vs_agentic_rag.index import Index


class Library:
    def __init__(self, index: Index, graph: Graph) -> None:
        self.index, self.graph = index, graph

    def passage(self, passage_id: str) -> Passage:
        return self.index.passages[self.index.number[passage_id]]


def build(extract: str = "rules") -> dict:
    """Build index and graph from the downloaded passages. Returns what each of them cost."""
    passages = data.passages()
    onnx.embed("load the model before the clock starts")
    start = time.perf_counter()
    index = Index(passages)
    np.save(config.DATA / "vectors.npy", index.vectors)
    built = time.perf_counter()
    tokens = failed = 0
    mentions = graph.extract(passages)
    if extract == "model":
        for p in passages:
            found, reply = extraction.extract(p)
            tokens += reply.input_tokens + reply.output_tokens
            if found is None:
                failed += 1  # this passage keeps the names found by rules
            else:
                mentions[p.id] = found
    graph.save(mentions, config.DATA / "graph.json")
    net = Graph(index, mentions).net
    done = time.perf_counter()
    cost = {
        "passages": len(passages),
        "index_seconds": round(built - start, 1),
        "index_bytes": (config.DATA / "vectors.npy").stat().st_size,
        "graph_seconds": round(done - built, 1),
        "graph_bytes": (config.DATA / "graph.json").stat().st_size,
        "graph_names": sum(n.startswith("name:") for n in net),
        "graph_edges": net.number_of_edges(),
        "graph_tokens": tokens,
        "graph_failed": failed,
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
