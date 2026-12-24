"""Extraction by a language model: the optional, expensive way to find the names for the graph."""

import json
from collections.abc import Callable

from graph_vs_agentic_rag import llm
from graph_vs_agentic_rag.data import Passage
from graph_vs_agentic_rag.names import bare, norm

SYSTEM = """List the facts of the passage as triples of subject, relation and object. Use the full \
names of people, places, works and organisations, never "he" or "the city"."""
PARTS = ("subject", "relation", "object")


def _strict(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


SCHEMA = _strict(
    {"facts": {"type": "array", "items": _strict({p: {"type": "string"} for p in PARTS})}}
)


def forecast(passages: int) -> tuple[int, int]:
    """Tokens in and out, rounded up from the local model."""
    return passages * 250, passages * 300


def extract(
    passage: Passage, complete: Callable = llm.complete
) -> tuple[list[str] | None, llm.Completion]:
    """The names in one passage, or None if the reply is no use, and what the call cost."""
    message = f"{passage.title}: {passage.text}"
    reply = complete(SYSTEM, message, SCHEMA, 0, 800)
    try:
        facts = json.loads(reply.text)["facts"]
    except (ValueError, KeyError):  # most often a reply that was cut off at the limit
        return None, reply
    found = [norm(bare(passage.title))]
    found += [norm(fact[part]) for fact in facts for part in ("subject", "object")]
    return [n for n in dict.fromkeys(found) if n], reply
