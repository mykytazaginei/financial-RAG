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
| Generation | `src/answer.py` | Answers with `ministral-3:8b` (Ollama), citing sources. Uses the top 5 reranked chunks. |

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
python src/evaluate.py      # retrieval metrics
python src/eval_answers.py  # writes eval/answers.jsonl
```

## Evaluation

`eval/questions.jsonl` holds 24 hand-written questions in several types: simple, explanation, composite, year trap, calculation, table lookup, false premise and no answer.

### Retrieval

Each question whose answer is in the parsed paragraphs lists the ids of those paragraphs. There are 16 such questions. The other 8 have no paragraph to find (the answer is only in a table, or not in the report) and are left out of the retrieval metrics.

| Retrieval | recall@5 | MRR (top 5) |
|---|---|---|
| BGE-M3 | 0.75 | 0.51 |
| BGE-M3 + reranker | **0.81** | **0.80** |

With the reranker, the first relevant chunk is ranked first for 12 questions out of 16, against 5 without it. One question (the dividend) drops from rank 2 to rank 3.

### Answers

Answers from `ministral-3:8b` with the reranked context, graded by hand.

| Questions | Correctness | Faithfulness |
|---|---|---|
| 1-15 (mostly facts stated in the text) | 0.90 | 1.00 |
| 16-24 (tables, calculations, false premises) | 0.44 | 0.56 |
| All 24 | **0.73** | **0.83** |

Correctness: 1 = matches the expected answer, 0.5 = partial, 0 = wrong or missing. Faithfulness: 1 = nothing outside the retrieved context, 0 = otherwise.

The harder questions show three weaknesses:

- **Tables.** Facts that are only in tables (headcount, revenue of a Division) are not indexed. The model says it cannot answer.
- **Calculations.** Lacking the previous year's revenue, the model invented a way to derive it and got it wrong.
- **False premises.** Asked why a figure rose or fell when it did the opposite, the model partly goes along and adds explanations that the context does not support.

The set is small: a single question moves recall by about 6 points, so these numbers are preliminary.

## Error analysis

Two questions find no relevant chunk in the top 5, with or without reranking: question 7 below and question 23, a false-premise question added later and not analysed yet.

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
- Answers are graded by hand, on a small set.

## Next steps

- Parse tables, so that figures can be looked up and computed with.
- Make the prompt handle false premises and missing figures.
- Fix the failing questions: test chunk size and hybrid search (BM25 + embeddings).
- Add other companies.
