from sentence_transformers import CrossEncoder
from search import search, chunks

model = CrossEncoder("BAAI/bge-reranker-v2-m3")

def search_rerank(query : str, k = 5):
    candidats = search(query, k=20)
    pairs = []
    result = []
    
    for idx, _ in candidats:
        chunk = chunks[idx]
        title = " > ".join(chunk["section"])
        text = title + "\n" + chunk["text"]
        pairs.append((query, text))

    scores = model.predict(pairs, convert_to_tensor=True)
    for index in scores.argsort(descending=True)[:k]:
            result.append((int(candidats[index][0]), float(scores[index])))

    return result

if __name__ == "__main__":
    print(search_rerank("Pourquoi la marge brute a-t-elle augmenté en 2025 ?"))