import json
import sys
from pathlib import Path

from search import search, chunks
from rerank import search_rerank

ROOT = Path(__file__).resolve().parents[1]
questions_path = ROOT / "eval" / "questions.jsonl"


def load_question(question_id: int) -> dict:
    with open(questions_path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["id"] == question_id:
                return q
    sys.exit(f"No question with id {question_id}")


def find_rank(results: list, idx: int):
    for rank, (found, _) in enumerate(results, start=1):
        if found == idx:
            return rank
    return None


def show(idx: int, max_chars: int = 500) -> None:
    chunk = chunks[idx]
    print("Section:", " > ".join(chunk["section"]))
    print(f"Length: {len(chunk['text'])} characters")
    print(chunk["text"][:max_chars])


def diagnose(question_id: int) -> None:
    q = load_question(question_id)
    relevant = set(q["relevant_ids"])
    if not relevant:
        sys.exit("This question has no answer in the report, nothing to look for")

    all_results = search(q["question"], k=len(chunks))
    reranked = search_rerank(q["question"], k=20)

    print("Question:", q["question"])
    print("Expected answer:", q["expected_answer"])

    print("\nExpected chunks")
    for idx, chunk in enumerate(chunks):
        found = relevant & set(chunk["ids"])
        if not found:
            continue
        print(f"\n{sorted(found)}")
        print("Search rank:", find_rank(all_results, idx), "of", len(chunks))
        print("Rerank rank:", find_rank(reranked, idx) or "not among the 20 candidates")
        show(idx, max_chars=1500)

    print("\nTop 3 after reranking")
    for rank, (idx, score) in enumerate(reranked[:3], start=1):
        mark = "  <- expected" if relevant & set(chunks[idx]["ids"]) else ""
        print(f"\n--- {rank}. score {score:.3f}{mark}")
        show(idx)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/debug.py <question_id>")
    diagnose(int(sys.argv[1]))
