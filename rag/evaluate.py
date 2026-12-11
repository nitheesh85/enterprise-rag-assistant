"""Offline evaluation: compare retrieval modes on a labelled question set.

Run:  python -m rag.evaluate

These are lexical proxy metrics that need no LLM, so the evaluation runs anywhere and is
reproducible. They are NOT RAGAS scores. See the README for how to add an LLM judge.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from .generator import ExtractiveGenerator
from .loader import load_chunks
from .pipeline import DEFAULT_DOCS, RAGPipeline
from .retrieval import Hit, HybridRetriever, tokenize

EVAL_SET = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"


def keyword_tokens(keywords: list[str]) -> set[str]:
    return set(tokenize(" ".join(keywords)))


def first_hit_rank(hits: list[Hit], item: dict) -> int | None:
    """1-based rank of the first retrieved chunk from the right source holding every keyword."""
    needed = keyword_tokens(item["keywords"])
    for rank, hit in enumerate(hits, 1):
        if hit.chunk.source == item["source"] and needed <= set(tokenize(hit.chunk.text)):
            return rank
    return None


def answer_recall(answer: str, item: dict) -> float:
    needed = keyword_tokens(item["keywords"])
    return len(needed & set(tokenize(answer))) / len(needed) if needed else 0.0


def evaluate_mode(retriever: HybridRetriever, items: list[dict], mode: str, k: int = 4) -> dict:
    pipeline = RAGPipeline(retriever, ExtractiveGenerator(retriever), mode=mode, k=k)
    answerable = [i for i in items if i["answerable"]]
    unanswerable = [i for i in items if not i["answerable"]]

    ranks = [first_hit_rank(retriever.search(i["question"], k=k, mode=mode), i) for i in answerable]
    results = [pipeline.ask(i["question"]) for i in answerable]
    refusals = [pipeline.ask(i["question"]) for i in unanswerable]

    return {
        "mode": mode,
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        f"hit@{k}": sum(r is not None for r in ranks) / len(ranks),
        "mrr": mean((1 / r) if r else 0.0 for r in ranks),
        "answer_recall": mean(
            answer_recall(res.answer, i) if not res.refused else 0.0 for res, i in zip(results, answerable)
        ),
        "faithfulness": mean(res.grounding for res in results if not res.refused) if results else 0.0,
        "false_refusals": sum(r.refused for r in results) / len(results),
        "correct_refusals": sum(r.refused for r in refusals) / len(refusals) if refusals else 1.0,
    }


def to_markdown(rows: list[dict], k: int = 4) -> str:
    cols = ["mode", "hit@1", f"hit@{k}", "mrr", "answer_recall", "faithfulness", "false_refusals", "correct_refusals"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in rows:
        cells = [row["mode"]] + [f"{row[c]:.2f}" for c in cols[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    retriever = HybridRetriever(load_chunks(DEFAULT_DOCS))
    rows = [evaluate_mode(retriever, items, mode) for mode in HybridRetriever.MODES]
    table = to_markdown(rows)
    n_ans = sum(i["answerable"] for i in items)
    header = f"{n_ans} answerable and {len(items) - n_ans} unanswerable questions, {len(retriever.chunks)} chunks.\n\n"
    print(header + table)
    out = EVAL_SET.parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "eval_results.md").write_text(header + table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
