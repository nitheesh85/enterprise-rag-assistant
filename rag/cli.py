"""Ask a question from the terminal:  python -m rag.cli "How many days of annual leave do I get?" """
from __future__ import annotations

import argparse

from .pipeline import DEFAULT_DOCS, build_pipeline
from .retrieval import HybridRetriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the policy assistant a question")
    parser.add_argument("question")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="folder of .md/.txt documents")
    parser.add_argument("--mode", default="hybrid_rerank", choices=HybridRetriever.MODES)
    parser.add_argument("--llm", action="store_true", help="generate with Claude (needs ANTHROPIC_API_KEY)")
    args = parser.parse_args(argv)

    result = build_pipeline(args.docs, mode=args.mode, use_llm=args.llm).ask(args.question)
    print(result.answer)
    for i, cite in enumerate(result.citations, 1):
        print(f"  [{i}] {cite.label()}")
    if result.refused:
        print(f"  (refused: {result.reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
