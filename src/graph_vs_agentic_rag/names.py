"""Names in a text, found by capital letters. No model, so extraction costs no tokens."""

import re

from graph_vs_agentic_rag.index import STOPWORDS

WORD = r"[^\W\d_a-zß-öø-ÿ][\w'’.-]*"  # starts with a capital letter
LINK = r"(?:of|the|de|la|le|du|von|van|al|bin|di|da|del|y|&)"
NAME = re.compile(rf"{WORD}(?:\s+(?:{LINK}\s+){{0,2}}{WORD}|\s+\d+)*")


def norm(text: str) -> str:
    return " ".join(re.sub(r"\W+", " ", re.sub(r"['’]s\b", "", text)).casefold().split())


def bare(title: str) -> str:
    """'Green (Steve Hillage album)' -> 'Green'"""
    return re.sub(r"\s*\(.*?\)", "", title).strip() or title


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[^\W\d_a-z])", text)


def names(text: str) -> list[str]:
    """Names in the order of the text, each once, as norm() writes them.

    A single word at the start of a sentence counts only if the text also has it, with a capital
    letter, somewhere else: "Many" is not a name, "Finland" probably is.
    """
    found: dict[str, None] = {}
    unsure = []
    for sentence in sentences(text):
        for match in NAME.finditer(sentence):
            tokens = match[0].split()
            while tokens and norm(tokens[0]) in STOPWORDS:
                tokens = tokens[1:]
            name = norm(" ".join(tokens))
            if len(name) < 2 or name.isdigit():
                continue
            if match.start() == 0 and len(tokens) == 1 and len(match[0].split()) == 1:
                unsure.append(name)
            else:
                found.setdefault(name)
    parts = {word for name in found for word in name.split()}
    for name in unsure:
        if name in parts:
            found.setdefault(name)
    return list(found)
