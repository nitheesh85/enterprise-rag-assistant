# Enterprise RAG Assistant

A question-answering assistant for company policy documents. Every answer cites the section it came from, and the system refuses questions the documents do not support instead of guessing.

It runs fully offline with no API key. An optional Claude generator is included for production-quality wording.

## How it works

```
question
  -> redact PII, block prompt injection          (guardrails.py)
  -> BM25 search + vector search                 (retrieval.py)
  -> reciprocal rank fusion of both rankings
  -> rerank the top candidates
  -> refuse if no passage covers the question    (relevance guardrail)
  -> generate answer with citations              (generator.py)
  -> refuse if the answer is not grounded        (grounding guardrail)
```

| Piece | What it does |
|---|---|
| `loader.py` | Splits documents by heading, then packs lines into chunks with one line of overlap. Chunks never cross a heading, so every citation names a real section. |
| `retrieval.py` | BM25 (own implementation) and character n-gram TF-IDF vectors, merged with reciprocal rank fusion, then reranked on weighted term coverage, phrase overlap and heading match. |
| `generator.py` | `ExtractiveGenerator` builds answers from the best-matching sentences (offline). `ClaudeGenerator` calls the Anthropic Messages API with a context-only prompt. |
| `guardrails.py` | PII redaction, prompt-injection screening, and a grounding check that compares the answer to the retrieved text. |
| `evaluate.py` | Compares the four retrieval modes on a labelled question set. |

## Run it

```bash
pip install -r requirements.txt
python -m rag.cli "How many days of annual leave do I get each year?"
python -m rag.evaluate        # prints the comparison table, writes results/eval_results.md
python -m pytest              # 27 tests

# optional: generate with Claude
export ANTHROPIC_API_KEY=...
python -m rag.cli --llm "How long are security audit logs stored?"
```

Put your own `.md` or `.txt` files in a folder and pass it with `--docs`.

## Results

Measured on this repo's sample data: 4 fictional policy documents (15 chunks), 22 answerable and 7 unanswerable questions in `data/eval_set.json`.

| mode | hit@1 | hit@4 | mrr | answer_recall | faithfulness | false_refusals | correct_refusals |
|---|---|---|---|---|---|---|---|
| bm25 | 0.95 | 1.00 | 0.98 | 0.91 | 1.00 | 0.05 | 1.00 |
| dense | 1.00 | 1.00 | 1.00 | 0.91 | 1.00 | 0.05 | 1.00 |
| hybrid | 0.95 | 1.00 | 0.98 | 0.91 | 1.00 | 0.05 | 1.00 |
| hybrid_rerank | 1.00 | 1.00 | 1.00 | 0.91 | 1.00 | 0.05 | 1.00 |

How to read this honestly:

- **The corpus is tiny.** With 15 chunks every method finds the right passage, so the retrieval modes barely differ. The numbers show the evaluation harness works. They do not prove hybrid search beats BM25. Test that on your own larger document set.
- **Metrics are lexical proxies, not RAGAS.** `answer_recall` checks that the expected facts appear in the answer. `faithfulness` is the share of answer words found in the retrieved text. Both run without an LLM so results are reproducible. For LLM-judged faithfulness and relevance, run RAGAS or a Claude judge over the same `eval_set.json`.
- **Thresholds were tuned on this same small set.** `min_support=0.35` sits just above the closest unanswerable question (0.31). Tune on a held-out set before trusting it.
- **"Dense" here is character n-gram TF-IDF, not a neural embedding.** The `Embedder` interface in `retrieval.py` lets you plug in a real embedding model.

## Known limitations

- Vocabulary mismatch is still a problem. "How much is paid per kilometre for using my own car?" is refused because the policy says "personal vehicle". A neural embedder would fix this.
- The grounding check is lexical. It catches drift away from the sources, not a subtly wrong number built from source words.
- The Claude generator is tested with a mocked HTTP call. It has not been run against the live API in this repo's tests.

## Project layout

```
rag/            loader, retrieval, generator, guardrails, pipeline, evaluate, cli
data/docs/      sample policy documents
data/eval_set.json
results/        latest evaluation table
tests/          27 tests
```
