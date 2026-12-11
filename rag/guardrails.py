"""Input and output guardrails: PII redaction, prompt-injection screening, grounding check."""
from __future__ import annotations

import re

from .retrieval import Hit, tokenize

_PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\d)")),
    ("ID_NUMBER", re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")),
]

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|rules)", re.I),
    re.compile(r"disregard\s+.{0,40}(instructions|rules|guidelines)", re.I),
    re.compile(r"(reveal|show|print)\s+(me\s+)?(your\s+)?(system\s+)?prompt", re.I),
    re.compile(r"\byou are now\b", re.I),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace emails, phone numbers and 12-digit ID numbers. Returns (clean text, kinds found)."""
    found: list[str] = []
    for kind, pattern in _PII_PATTERNS:
        if pattern.search(text):
            found.append(kind)
            text = pattern.sub(f"[{kind}]", text)
    return text, found


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def grounding_score(answer_text: str, hits: list[Hit]) -> float:
    """Share of the answer's content words that appear in the retrieved context (0..1).
    A cheap lexical check that catches answers drifting away from the sources."""
    answer_tokens = tokenize(re.sub(r"\[[^\]]*\]", " ", answer_text))
    if not answer_tokens:
        return 0.0
    context: set[str] = set()
    for hit in hits:
        context.update(tokenize(f"{hit.chunk.section} {hit.chunk.text}"))
    return sum(1 for t in answer_tokens if t in context) / len(answer_tokens)
