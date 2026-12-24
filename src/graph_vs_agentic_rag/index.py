"""The flat index: a vector and a bag of words per passage, two rankings merged into one."""

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from graph_vs_agentic_rag import onnx
from graph_vs_agentic_rag.data import Passage

STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from had has have how in is it its of on or that"
    " the their these this to was were what when where which who whom whose why will with".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in STOPWORDS]


class Index:
    def __init__(self, passages: list[Passage], vectors: np.ndarray | None = None) -> None:
        self.passages = passages
        self.number = {p.id: n for n, p in enumerate(passages)}
        if vectors is None:
            vectors = np.stack([onnx.embed(f"{p.title}: {p.text}") for p in passages])
        self.vectors = vectors.astype(np.float32)
        self._count_words()

    def _count_words(self, k1: float = 1.2, b: float = 0.75) -> None:
        """BM25, computed once per word and passage."""
        counts = [Counter(words(f"{p.title} {p.text}")) for p in self.passages]
        self.column = {w: n for n, w in enumerate(sorted(set().union(*counts)))}
        length = np.array([sum(c.values()) for c in counts])
        seen_in = Counter(w for c in counts for w in c)
        n, mean = len(counts), length.mean()
        data, row, column = [], [], []
        for number, c in enumerate(counts):
            for word, f in c.items():
                idf = np.log(1 + (n - seen_in[word] + 0.5) / (seen_in[word] + 0.5))
                norm = f + k1 * (1 - b + b * length[number] / mean)
                data.append(idf * f * (k1 + 1) / norm)
                row.append(number)
                column.append(self.column[word])
        self.bm25 = csr_matrix((data, (row, column)), shape=(n, len(self.column)))

    def by_meaning(self, query: str) -> np.ndarray:
        return self.vectors @ onnx.embed(query, query=True)

    def by_words(self, query: str) -> np.ndarray:
        columns = [self.column[w] for w in set(words(query)) if w in self.column]
        return np.asarray(self.bm25[:, columns].sum(axis=1)).ravel()

    def search(self, query: str, k: int = 5) -> list[Passage]:
        """Reciprocal rank fusion of both rankings."""
        score = np.zeros(len(self.passages))
        for scores in (self.by_meaning(query), self.by_words(query)):
            best = np.argsort(-scores, kind="stable")[:50]
            score[best] += 1 / (60 + np.arange(len(best)))
        return [self.passages[n] for n in np.argsort(-score, kind="stable")[:k]]
