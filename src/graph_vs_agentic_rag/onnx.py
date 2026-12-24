"""Two small 8-bit models on the CPU: one turns texts into vectors, one grades query and passage."""

from functools import lru_cache

import numpy as np

from graph_vs_agentic_rag import config

EMBEDDER = ("Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3")
GRADER = ("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec")
FILES = ("tokenizer.json", "onnx/model_int8.onnx")


class Onnx:
    """One text at a time: in a batch, the numbers of an int8 model depend on the neighbours."""

    def __init__(self, repo: str, revision: str) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        folder = config.MODELS / repo.split("/")[1]
        for name in FILES:
            if not (folder / name).exists():
                hf_hub_download(repo, name, revision=revision, local_dir=folder)
        self.tokenizer = Tokenizer.from_file(str(folder / FILES[0]))
        self.tokenizer.enable_truncation(512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(folder / FILES[1]), options, providers=["CPUExecutionProvider"]
        )

    def run(self, *texts: str) -> np.ndarray:
        tokens = self.tokenizer.encode(*texts)
        feed = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,
        }
        feed = {name: np.array([ids], dtype=np.int64) for name, ids in feed.items()}
        return self.session.run(None, feed)[0][0]


@lru_cache(maxsize=2)
def model(repo: str, revision: str) -> Onnx:
    return Onnx(repo, revision)


def embed(text: str, query: bool = False) -> np.ndarray:
    if query:
        text = f"Represent this sentence for searching relevant passages: {text}"
    first = model(*EMBEDDER).run(text)[0]
    return first / np.linalg.norm(first)


def grade(query: str, text: str) -> float:
    """How well the text answers the query: a logit, higher is better."""
    return float(model(*GRADER).run(query, text)[0])
