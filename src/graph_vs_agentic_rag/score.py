"""Scores by code: exact match and F1 of the answer words, as in SQuAD and MuSiQue."""

import re
import string
from collections import Counter

from graph_vs_agentic_rag.systems import NOT_FOUND


def plain(text: str) -> list[str]:
    text = "".join(c for c in text.casefold() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def says_not_found(answer: str) -> bool:
    return not answer.strip() or NOT_FOUND in answer.casefold()


def exact(answer: str, accepted: list[str]) -> bool:
    return any(plain(answer) == plain(a) for a in accepted)


def f1(answer: str, accepted: list[str]) -> float:
    return max((_f1(plain(answer), plain(a)) for a in accepted), default=0.0)


def _f1(answer: list[str], accepted: list[str]) -> float:
    same = sum((Counter(answer) & Counter(accepted)).values())
    return 2 * same / (len(answer) + len(accepted)) if same else 0.0
