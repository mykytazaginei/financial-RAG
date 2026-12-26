import json
from pathlib import Path
from search import search, chunks 
from rerank import search_rerank

ROOT = Path(__file__).resolve().parents[1]
input_path = ROOT / "eval" / "questions.jsonl" 

with open(input_path, encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

def recall_at_k(query_result, relevant_ids, k=5):   
    found = set()
    for idx, _ in query_result[:k]:
        found.update(chunks[idx]["ids"])

    relevant_ids_set = set(relevant_ids)
    return len(found & relevant_ids_set)/len(relevant_ids_set)

def reciprocal_rank(query_result, relevant_ids, k=5):
    for (rank, (idx, _ )) in enumerate(query_result[:k], start=1):
        if set(chunks[idx]["ids"]) & set(relevant_ids):
            return 1.0 / rank
    return 0.0
   
if __name__ == "__main__":
    recalls = []
    rrs = []
    for q in questions:
        if q["relevant_ids"] == []:
            continue

        results= search_rerank(q["question"])

        recall = recall_at_k(results, q["relevant_ids"])
        recalls.append(recall)
        print(f"{q["id"]} recall : {recall}")

        rr = reciprocal_rank(results, q["relevant_ids"])
        rrs.append(rr)
        print(f"{q["id"]} reciprocal rank : {rr}")

    print(f"Mean recall : {sum(recalls)/len(recalls)}")
    print(f"Mean reciprocal rank : {sum(rrs)/len(rrs)}")
