import json
import sys
import ollama
from pathlib import Path
from search import chunks
from rerank import search_rerank

ROOT = Path(__file__).resolve().parents[1]
questions_path = ROOT / "eval" / "questions.jsonl"

questions = []

with open(questions_path, encoding="utf-8") as f:
     for line in f:
          questions.append(json.loads(line))

def build_context(results: list) -> str:
    blocks = []
    for rank, (idx, _) in enumerate(results, start=1):
        chunk = chunks[idx]
        section = " > ".join(chunk["section"]) if chunk.get("section") else "Without section"
        blocks.append(f"[{rank}] {section}\n{chunk['text']}")
    return "\n\n".join(blocks)


def ask_rag(question, model: str = "ministral-3:8b"):
    results = search_rerank(question)

    context = build_context(results)

    system_prompt = (
        "You are a precise analytical assistant. Answer the question EXCLUSIVELY based on the context provided.\n"
        "Rules:\n"
        "1. Answer in the same language as the question.\n"
        "2. Be sure to include source numbers in square brackets (e.g., [1], [2]) after each fact.\n"
        "3. If the context does not provide an answer to the question, honestly state that and do not make up information."
    )

    user_prompt = f"Context: {context}\nQuestion: {question}"

    response = ollama.chat(
        model=model,
        messages = [
            {"role": "system", "content" : system_prompt},
            {"role" : "user", "content" : user_prompt}
        ],
        options={
            "temperature": 0.1, 
            "num_ctx": 8192,
        },
    )

    print("Response")
    print(response["message"]["content"])

    print("Sources")
    sources = []
    for rank, (idx, score) in enumerate(results, start=1):
        chunk = chunks[idx]
        section = " > ".join(chunk["section"]) if chunk.get("section") else "Without section"
        sources.append((chunk["ids"], score, section))
        print(f"[{rank}] (score: {score:.3f}) {section}")

    return response["message"]["content"], sources

if __name__ == "__main__":
    for q in questions:
        print(f"{q["id"]} {q["question"]}")
        response, sources = ask_rag(q["question"])