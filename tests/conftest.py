"""An invented corpus and a stand-in for the embedding model, so that tests need no download."""

import json
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from graph_vs_agentic_rag import config, graph, onnx
from graph_vs_agentic_rag.data import Passage
from graph_vs_agentic_rag.graph import Graph
from graph_vs_agentic_rag.index import Index, words
from graph_vs_agentic_rag.library import Library

PASSAGES = [
    Passage("p0", "Blue Harbour (film)", "Blue Harbour is a 1994 drama directed by Ana Lind."),
    Passage("p1", "Ana Lind", "Ana Lind grew up in Torvik. Her father ran a bakery."),
    Passage("p2", "Torvik", "Torvik is a town on the river Selk. It has 9,000 inhabitants."),
    Passage("p3", "Blue whale", "The blue whale is the largest animal. It lives in every ocean."),
    Passage("p4", "Harbour", "A harbour is a place where ships shelter. Many have a crane."),
    Passage("p5", "Film", "A film is a series of images. The first film was shown in 1895."),
    Passage("p6", "Selk", "The Selk rises near Dorn. It was dammed in 1931."),
    Passage("p7", "Dorn", "Dorn is known for glass. The director of its museum is Per Holm."),
    Passage("p8", "Crane", "A crane lifts loads. Cranes were known in ancient Greece."),
    Passage("p9", "Bakery", "A bakery sells bread. It opens early in the morning."),
]


def fake_embed(text: str, query: bool = False) -> np.ndarray:
    vector = np.full(256, 1e-3)
    for word in words(text):
        vector[zlib.crc32(word.encode()) % 256] += 1
    return vector / np.linalg.norm(vector)


def write_corpus(folder: Path) -> Path:
    """The files that `gva setup` would leave behind, for the invented corpus."""
    lines = "\n".join(json.dumps(asdict(p)) for p in PASSAGES)
    (folder / "passages.jsonl").write_text(lines + "\n", encoding="utf-8")
    np.save(folder / "vectors.npy", Index(PASSAGES).vectors)
    graph.save(graph.extract(PASSAGES), folder / "graph.json")
    (folder / "build.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.fixture
def corpus(monkeypatch, tmp_path) -> Path:
    monkeypatch.setattr(onnx, "embed", fake_embed)
    monkeypatch.setattr(config, "DATA", write_corpus(tmp_path))
    return tmp_path


@pytest.fixture
def library(monkeypatch) -> Library:
    monkeypatch.setattr(onnx, "embed", fake_embed)
    index = Index(PASSAGES)
    return Library(index, Graph(index, graph.extract(PASSAGES)))
