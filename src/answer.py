import ollama
from search import search, chunks

def build_context(results: list) -> str:
    blocks = []
    for rank, (idx, _) in enumerate(results, start=1):
        chunk = chunks[idx]
        section = " > ".join(chunk["section"]) if chunk.get("section") else "Without section"
        blocks.append(f"[{rank}] {section}\n{chunk['text']}")
    return "\n\n".join(blocks)


def ask_rag(question, model: str = "ministral-3:8b") -> None:
    results = search(question)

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
    for rank, (idx, score) in enumerate(results, start=1):
            chunk = chunks[idx]
            section = " > ".join(chunk["section"]) if chunk.get("section") else "Without section"
            print(f"[{rank}] (score: {score:.3f}) {section}")

if __name__ == "__main__":
    ask_rag("Pourquoi la marge brute a-t-elle augmenté en 2025 ?")