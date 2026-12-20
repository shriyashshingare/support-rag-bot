"""Retrieval-augmented answering with citations and a confidence gate."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .llm import get_llm
from .store import Hit, VectorStore

SYSTEM = (
    "You are a customer-support assistant. Answer ONLY from the numbered context. "
    "Cite sources inline like [1]. If the context does not contain the answer, reply exactly: "
    "HANDOFF. Keep answers under 120 words."
)
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.12"))


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    handoff: bool = False
    provider: str = ""


def _offline(system: str, prompt: str) -> str:
    """Extractive fallback: pick the context sentences that best overlap the question."""
    question = prompt.rsplit("Question:", 1)[-1].lower()
    q_words = {w for w in re.findall(r"[a-z0-9]+", question) if len(w) > 3}
    best: list[tuple[int, str, str]] = []
    for m in re.finditer(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQuestion:)", prompt, re.S):
        ref, body = m.group(1), m.group(2)
        for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
            words = set(re.findall(r"[a-z0-9]+", sent.lower()))
            score = len(q_words & words)
            if score:
                best.append((score, sent.strip(), ref))
    if not best:
        return "HANDOFF"
    best.sort(key=lambda x: -x[0])
    picked = best[:2]
    return " ".join(f"{s} [{r}]" for _, s, r in picked)


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n".join(f"[{i}] ({h.chunk.source} › {h.chunk.section})\n{h.chunk.text}"
                    for i, h in enumerate(hits, 1))
    return f"Context:\n{ctx}\nQuestion: {question}"


def answer(store: VectorStore, question: str, k: int = 4) -> Answer:
    hits = store.search(question, k=k)
    top = hits[0].score if hits else 0.0
    if not hits or top < MIN_SCORE:
        return Answer("I'm not sure about that one, so I've passed it to a human agent.",
                      confidence=top, handoff=True)
    llm = get_llm(_offline)
    reply = llm.complete(SYSTEM, build_prompt(question, hits)).strip()
    if reply.upper().startswith("HANDOFF"):
        return Answer("I couldn't find that in our help docs, so I've passed it to a human agent.",
                      confidence=top, handoff=True, provider=llm.name)
    used = {int(n) for n in re.findall(r"\[(\d+)\]", reply)}
    cites = [{"ref": i, "source": h.chunk.source, "section": h.chunk.section,
              "score": round(h.score, 3)}
             for i, h in enumerate(hits, 1) if i in used]
    return Answer(reply, cites, round(top, 3), False, llm.name)
