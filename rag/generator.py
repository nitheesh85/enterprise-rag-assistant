"""Answer generation. ExtractiveGenerator works offline; ClaudeGenerator calls the Anthropic API."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import requests

from .retrieval import Hit, HybridRetriever, tokenize

NO_ANSWER = "I don't know based on the provided documents."


@dataclass(frozen=True)
class Citation:
    source: str
    section: str
    chunk_id: str

    def label(self) -> str:
        return f"{self.source} § {self.section}"


@dataclass
class Answer:
    text: str
    citations: list[Citation]


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s for line in text.splitlines() for s in _SENTENCE_END.split(line.strip()) if s]


class ExtractiveGenerator:
    """Builds the answer from the sentences that best cover the question. No model needed,
    so every word of the answer is guaranteed to come from a cited source."""

    def __init__(self, retriever: HybridRetriever, max_sentences: int = 2, min_score: float = 0.2):
        self.retriever = retriever
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        terms = set(tokenize(question))
        total = sum(self.retriever.bm25.idf(t) for t in terms)
        if not total:
            return Answer("", [])
        scored: list[tuple[float, int, Hit, str]] = []
        seen: set[str] = set()
        for rank, hit in enumerate(hits):
            for sentence in split_sentences(hit.chunk.text):
                if sentence in seen:
                    continue
                seen.add(sentence)
                tokens = set(tokenize(sentence))
                found = sum(self.retriever.bm25.idf(t) for t in terms if t in tokens)
                scored.append((found / total, -rank, hit, sentence))
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        if not scored or scored[0][0] < self.min_score:
            return Answer("", [])
        # keep only sentences nearly as relevant as the best one, so answers stay on point
        floor = max(self.min_score, 0.8 * scored[0][0])
        picked = [row for row in scored if row[0] >= floor][: self.max_sentences]

        citations: list[Citation] = []
        parts: list[str] = []
        for _, _, hit, sentence in picked:
            cite = Citation(hit.chunk.source, hit.chunk.section, hit.chunk.id)
            labels = [c.label() for c in citations]
            if cite.label() not in labels:
                citations.append(cite)
                labels.append(cite.label())
            parts.append(f"{sentence} [{labels.index(cite.label()) + 1}]")
        return Answer(" ".join(parts), citations)


SYSTEM_PROMPT = (
    "You answer questions about company policy using only the numbered context passages. "
    "Cite the passages you use as [1], [2]. If the context does not contain the answer, "
    f'reply exactly: "{NO_ANSWER}" Never use outside knowledge.'
)


class ClaudeGenerator:
    """Generates the answer with Claude through the Anthropic Messages API.
    Set ANTHROPIC_API_KEY, and optionally RAG_MODEL, to use it."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 30):
        self.model = model or os.getenv("RAG_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    @staticmethod
    def build_prompt(question: str, hits: list[Hit]) -> str:
        context = "\n\n".join(
            f"[{i}] ({h.chunk.source} § {h.chunk.section})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
        )
        return f"Context:\n{context}\n\nQuestion: {question}"

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        response = requests.post(
            self.URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 400,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": self.build_prompt(question, hits)}],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        blocks = response.json()["content"]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        citations = [
            Citation(hits[n - 1].chunk.source, hits[n - 1].chunk.section, hits[n - 1].chunk.id)
            for n in used
        ]
        return Answer(text, citations)
