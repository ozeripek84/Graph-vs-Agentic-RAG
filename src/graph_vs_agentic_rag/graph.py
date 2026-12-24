"""The knowledge graph: passages and the names in them.

An edge says "this passage names X", and the sentence that does so is the relation. Two passages
are neighbours if they share a name; a rare name is a stronger link than a common one.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from graph_vs_agentic_rag.data import Passage
from graph_vs_agentic_rag.index import Index
from graph_vs_agentic_rag.names import bare, names, norm, sentences

SEEDS = 3  # passages of the flat search from which the walk starts
DAMPING = 0.85  # chance that the walk goes on; otherwise it jumps back to a seed
SIMILARITY = 10  # weight of the similarity to the question against the link strength


def extract(passages: list[Passage]) -> dict[str, list[str]]:
    """Passage id -> names. Titles are names too, wherever they occur in a text."""
    titles = {norm(bare(p.title)) for p in passages}
    longest = max(len(t.split()) for t in titles)
    found = {}
    for p in passages:
        inside = names(p.text)
        tokens = norm(p.text).split()
        for size in range(2, longest + 1):
            grams = (" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))
            inside += [g for g in grams if g in titles]
        found[p.id] = list(dict.fromkeys([norm(bare(p.title)), *inside]))
    return found


def mention(passage: Passage, name: str) -> str:
    """The first sentence with the name, or the first sentence if only the title has it."""
    lines = sentences(passage.text)
    return next((s for s in lines if f" {name} " in f" {norm(s)} "), lines[0])


class Graph:
    def __init__(self, index: Index, mentions: dict[str, list[str]]) -> None:
        self.index = index
        passages = len(mentions)
        seen_in = Counter(name for found in mentions.values() for name in found)
        self.net = nx.Graph()
        for passage, found in mentions.items():
            for name in found:
                if seen_in[name] > 1:  # a name in one passage only links nothing
                    weight = float(np.log(passages / seen_in[name]))
                    self.net.add_edge(passage, f"name:{name}", weight=weight)

    # --- tool of the agent ---------------------------------------------------------------

    def neighbours(self, node: str, query: str, k: int = 5) -> list[tuple[Passage, str, str]]:
        """Passages that share a name with a passage (or that have the name): the passage, the
        rarest shared name, and the sentence that has it."""
        start = [f"name:{norm(node)}"] if node not in self.index.number else None
        start = [n for n in start if n in self.net] if start else list(self.net.adj.get(node, ()))
        strength, best = defaultdict(float), {}
        for name in start:
            for passage, edge in self.net.adj[name].items():
                if passage == node:
                    continue
                strength[passage] += edge["weight"]
                best[passage] = max(best.get(passage, (0, "")), (edge["weight"], name[5:]))
        if not strength:
            return []
        order = self._rank(strength, self.index.by_meaning(query))[:k]
        linked = [(self.index.passages[self.index.number[p]], best[p][1]) for p in order]
        return [(p, name, mention(p, name)) for p, name in linked]

    # --- GraphRAG in one shot ------------------------------------------------------------

    def search(self, query: str, k: int) -> list[Passage]:
        """Personalised PageRank from the best passages of the flat search."""
        similarity = self.index.by_meaning(query)
        seeds = np.argsort(-similarity, kind="stable")[:SEEDS]
        share = similarity[seeds] - similarity[seeds].min() + 0.02
        start = {self.index.passages[n].id: float(s) for n, s in zip(seeds, share, strict=True)}
        inside = {p: s for p, s in start.items() if p in self.net}
        rank = {p: 1.0 for p in start}  # a seed without links stays in the result
        if inside:
            walk = nx.pagerank(self.net, alpha=DAMPING, personalization=inside, weight="weight")
            top = max(walk.values())
            rank |= {n: v / top for n, v in walk.items() if not n.startswith("name:")}
        order = self._rank(rank, similarity)
        if len(order) < k:  # few passages have links: fill up from the flat search
            order += [p.id for p in self.index.search(query, 2 * k) if p.id not in rank]
        order = order[:k]
        return [self.index.passages[self.index.number[p]] for p in order]

    def _rank(self, strength: dict[str, float], similarity: np.ndarray) -> list[str]:
        def score(p: str) -> float:
            near = float(similarity[self.index.number[p]])
            return float(np.log(strength[p] + 1e-6)) + SIMILARITY * near

        return sorted(strength, key=lambda p: (-score(p), p))


def save(mentions: dict[str, list[str]], path: Path) -> None:
    path.write_text(json.dumps(mentions, ensure_ascii=False), encoding="utf-8")


def load(path: Path) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8"))
