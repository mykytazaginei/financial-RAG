from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

input_path_json = ROOT / "data" / "processed" / "loreal_2025_chunks.jsonl"
input_path_npy = ROOT / "data" / "processed" / "loreal_2025_chunks.npy"

with open(input_path_json, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

document_embeddings = np.load(input_path_npy)

model = SentenceTransformer("BAAI/bge-m3") 

def search(query, k=5):
    result = []
    query_embedding = model.encode_query(query, normalize_embeddings=True)
    scores = model.similarity(query_embedding, document_embeddings)[0]
    for index in scores.argsort(descending=True)[:k]:
        result.append((int(index), float(scores[index])))
    return result