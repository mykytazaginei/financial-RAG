# Financial RAG Assistant

Question answering over French companies' annual reports (Universal Registration Documents), with answers grounded in cited sources.

Current scope: L'Oréal 2025 report, in French.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Parsing | `src/parse.py` | Extracts paragraphs from the ESEF XHTML report and keeps the section path of each one. Tables are skipped. |
| Chunking | `src/chunk.py` | Merges paragraphs of the same section into chunks of up to 1500 characters. |
| Embedding | `src/embedding.py` | Embeds section path + text with `BAAI/bge-m3`. |
| Retrieval | `src/search.py` | Cosine similarity search. |
| Reranking | `src/rerank.py` | Rescores the top 20 candidates with the cross-encoder `BAAI/bge-reranker-v2-m3`. |
| Generation | `src/answer.py` | Answers with `ministral-3:8b` (Ollama), citing sources. Uses retrieval without reranking for now. |

## Setup

Requires Python 3.12+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate
pip install beautifulsoup4 numpy torch sentence-transformers ollama
ollama pull ministral-3:8b
```

Data is not part of the repository. Download the L'Oréal 2025 ESEF package from [info-financiere.gouv.fr](https://info-financiere.gouv.fr) and unzip it into `data/raw/loreal/2025/`.

```bash
python src/parse.py
python src/chunk.py
python src/embedding.py
python src/answer.py
python src/evaluate.py
```

## Evaluation

`eval/questions.jsonl` holds 15 hand-labelled questions: 12 with an answer in the report and 3 without. Each answerable question lists the ids of the paragraphs that contain the answer. Retrieval metrics are computed on the 12 answerable ones.

| Retrieval | recall@5 | MRR (top 5) |
|---|---|---|
| BGE-M3 | 0.74 | 0.50 |
| BGE-M3 + reranker | **0.83** | **0.82** |

With the reranker, the first relevant chunk is ranked first for 9 questions out of 12, against 3 without it. One question (the dividend) drops from rank 2 to rank 3.

The set is small: a single question moves recall by up to 8 points, so these numbers are preliminary.

## Error analysis

One question finds no relevant chunk in the top 5, with or without reranking.

**Question 7: acquisitions paid for in 2025 (asked in English).** The expected chunk is in the cash flow comments.

| Query language | Bi-encoder rank | Rank after reranking the top 50 |
|---|---|---|
| English | 34 | 19 |
| French | 28 | 13 |

The reranker puts notes about acquisitions from other years (December 2023, January 2024) above it: it matches the topic but weighs the year poorly. The expected chunk is mostly about cash flow. The query language is not the main cause, since the French version fails too.

**A labelling error, not a retrieval error.** The question on the number of Board meetings first scored 0: the report states the fact twice with different wording, and only one paragraph was labelled. The retriever had ranked the other one first.

## Limitations

- One company and one year.
- Tables are not parsed.
- Answer quality is not evaluated, only retrieval.

## Next steps

- Grow the evaluation set.
- Fix the remaining failing question: test chunk size and hybrid search (BM25 + embeddings).
- Use the reranker in answer generation.
- Parse tables and add other companies.
