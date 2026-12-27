from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data" / "processed" / "loreal_2025_chunks.jsonl"
output_path = ROOT / "data" / "processed" / "loreal_2025_chunks.npy"

texts = []
with open(input_path, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

for c in chunks:
    title = " > ".join(c["section"])
    texts.append(title + "\n" + c["text"])

model = SentenceTransformer("BAAI/bge-m3") 
model.max_seq_length = 1024 

document_embeddings = model.encode_document(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True)

np.save(output_path, document_embeddings)
