"""Draw the questions once and freeze their ids in evals/questions.json.

uv run python evals/choose_questions.py

A MuSiQue question is a chain of single questions, and many chains share links. Here no link occurs
both in the development and in the test questions, and a question shares at most one link with the
others of its set.
"""

import json
import random
from collections import Counter

from graph_vs_agentic_rag import config, data

# Four hops first: there are few of them that do not share links.
PLAN = [
    ("answerable", "dev", {4: 8}),
    ("answerable", "test", {4: 32, 3: 50, 2: 68}),
    ("answerable", "dev", {3: 16, 2: 20}),
    ("unanswerable", "test", {3: 10, 2: 30}),
    ("unanswerable", "dev", {3: 4, 2: 8}),
]


def links(question_id: str) -> list[str]:
    return question_id.split("__")[1].split("_")


def main() -> None:
    rows: dict[bool, dict[str, dict]] = {True: {}, False: {}}
    for row in data.rows():
        rows[row["answerable"]][row["id"]] = row
    ids = sorted(rows[True])
    random.Random(13).shuffle(ids)
    corpus: set[tuple] = set()  # every passage of the questions chosen so far
    missing: set[tuple] = set()  # the passages without which a question has no answer
    used = {"test": Counter(), "dev": Counter()}
    ends: set[str] = set()
    chosen = {kind: {"dev": [], "test": []} for kind in ("answerable", "unanswerable")}
    for kind, split, counts in PLAN:
        other = used["dev" if split == "test" else "test"]
        for hops, count in counts.items():
            left = count
            for i in ids:
                if not left:
                    break
                if data.hops(i) != hops or links(i)[-1] in ends:
                    continue
                if any(link in other for link in links(i)):
                    continue
                if sum(link in used[split] for link in links(i)) > 1:
                    continue
                here = {data.key(p) for p in rows[kind == "answerable"][i]["paragraphs"]}
                if here & missing:
                    continue
                if kind == "unanswerable":
                    whole = rows[True][i]["paragraphs"]
                    gone = {data.key(p) for p in whole if p["is_supporting"]} - here
                    if not gone or gone & corpus:
                        continue
                    missing |= gone
                corpus |= here
                used[split].update(links(i))
                ends.add(links(i)[-1])
                chosen[kind][split].append(i)
                left -= 1
            if left:
                raise SystemExit(f"{left} questions short: {kind}, {split}, {hops} hops")
    assert not corpus & missing
    config.QUESTION_IDS.write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    print({k: {s: len(i) for s, i in v.items()} for k, v in chosen.items()}, len(corpus))


if __name__ == "__main__":
    main()
