"""The full question-answering flow with guardrails around retrieval and generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .generator import NO_ANSWER, Citation, ExtractiveGenerator
from .guardrails import grounding_score, looks_like_injection, redact_pii
from .loader import load_chunks
from .retrieval import HybridRetriever

REFUSAL = "I can't answer that from the available policy documents."
DEFAULT_DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"


@dataclass
class Result:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    reason: str = ""
    support: float = 0.0
    grounding: float = 0.0
    pii_found: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator,
        mode: str = "hybrid_rerank",
        k: int = 4,
        min_support: float = 0.35,
        min_grounding: float = 0.6,
    ):
        self.retriever, self.generator = retriever, generator
        self.mode, self.k = mode, k
        self.min_support, self.min_grounding = min_support, min_grounding

    def _refuse(self, question: str, reason: str, **extra) -> Result:
        return Result(question=question, answer=REFUSAL, refused=True, reason=reason, **extra)

    def ask(self, question: str) -> Result:
        clean, pii = redact_pii(question)
        if looks_like_injection(clean):
            return self._refuse(clean, "possible prompt injection", pii_found=pii)

        hits = self.retriever.search(clean, k=self.k, mode=self.mode)
        support = max((h.coverage for h in hits), default=0.0)
        if support < self.min_support:
            return self._refuse(clean, "no sufficiently relevant passage", support=support, pii_found=pii)

        answer = self.generator.generate(clean, hits)
        if not answer.text or answer.text.strip().lower().startswith(NO_ANSWER.lower()[:12]):
            return self._refuse(clean, "no supported answer found", support=support, pii_found=pii)

        grounding = grounding_score(answer.text, hits)
        if grounding < self.min_grounding:
            return self._refuse(
                clean, "answer not grounded in sources", support=support, grounding=grounding, pii_found=pii
            )
        return Result(
            question=clean,
            answer=answer.text,
            citations=answer.citations,
            support=support,
            grounding=grounding,
            pii_found=pii,
        )


def build_pipeline(docs_dir: str | Path = DEFAULT_DOCS, mode: str = "hybrid_rerank", use_llm: bool = False, **kw):
    from .generator import ClaudeGenerator

    retriever = HybridRetriever(load_chunks(docs_dir))
    generator = ClaudeGenerator() if use_llm else ExtractiveGenerator(retriever)
    return RAGPipeline(retriever, generator, mode=mode, **kw)
