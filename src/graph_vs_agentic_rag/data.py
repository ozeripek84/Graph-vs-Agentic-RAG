"""Questions and passages: a fixed sample of MuSiQue (CC BY 4.0), downloaded, never committed.

evals/questions.json holds the ids. All passages of the chosen questions form one corpus, so every
question has to find its passages among those of all the others.
"""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from urllib.request import urlopen

from graph_vs_agentic_rag import config

# The official release is a file on Google Drive; this is an unchanged copy at a fixed revision.
SOURCE = (
    "https://huggingface.co/datasets/bdsaglam/musique/resolve/"
    "22873a405dd809893b22ada0b499299fb612d2df/musique_full_v1.0_dev.jsonl"
)
SHA256 = "8cab31d56a3a1c4ef491b205a8dab3f1ac9c66e472098c6cf1de4e20294f7a4a"


@dataclass
class Passage:
    id: str
    title: str
    text: str


@dataclass
class Question:
    id: str
    split: str  # "dev" for tuning, "test" for the results
    text: str
    hops: int
    answers: list[str]  # the answer and its aliases; empty if the corpus does not hold it
    support: list[str] = field(default_factory=list)  # ids of the passages that are needed


def rows() -> Iterator[dict]:
    """Every line of the source. Fails at the end if the file is not the expected one."""
    digest = hashlib.sha256()
    with urlopen(SOURCE, timeout=60) as response:
        for line in response:
            digest.update(line)
            yield json.loads(line)
    if digest.hexdigest() != SHA256:
        raise RuntimeError(f"{SOURCE} has changed")


def hops(question_id: str) -> int:
    return int(question_id[0])


def key(paragraph: dict) -> tuple[str, str]:
    return paragraph["title"].strip(), re.sub(r"\s+", " ", paragraph["paragraph_text"]).strip()


def download() -> None:
    chosen = json.loads(config.QUESTION_IDS.read_text(encoding="utf-8"))
    split = {i: name for name, ids in chosen["answerable"].items() for i in ids}
    without = {i: name for name, ids in chosen["unanswerable"].items() for i in ids}
    passages: dict[tuple, Passage] = {}
    questions = []
    for row in rows():
        name = (split if row["answerable"] else without).get(row["id"])
        if not name:
            continue
        support = []
        for paragraph in row["paragraphs"]:
            k = key(paragraph)
            passage = passages.setdefault(k, Passage(f"p{len(passages):04}", *k))
            if paragraph["is_supporting"]:
                support.append(passage.id)
        answers = [row["answer"], *row["answer_aliases"]] if row["answerable"] else []
        questions.append(
            Question(row["id"], name, row["question"], hops(row["id"]), answers, support)
        )
    config.DATA.mkdir(parents=True, exist_ok=True)
    write("passages", passages.values())
    write("questions", questions)


def write(name: str, items) -> None:
    lines = [json.dumps(asdict(i), ensure_ascii=False) for i in items]
    (config.DATA / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read(name: str) -> list[dict]:
    path = config.DATA / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `uv run gva setup` first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@lru_cache(maxsize=1)
def passages() -> list[Passage]:
    return [Passage(**p) for p in read("passages")]


def questions(split: str) -> list[Question]:
    return [q for q in (Question(**q) for q in read("questions")) if q.split == split]
