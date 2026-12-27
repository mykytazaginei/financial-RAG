import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data" / "processed" / "loreal_2025.jsonl"
output_path = ROOT / "data" / "processed" / "loreal_2025_chunks.jsonl"

MAX_CHARS = 1500


def split_table(text: str) -> list[str]:
    header, *rows = text.split("\n")
    parts = []
    part = header

    for row in rows:
        if part != header and len(part) + 1 + len(row) > MAX_CHARS:
            parts.append(part)
            part = header
        part += "\n" + row

    parts.append(part)
    return parts


chunks = []
current = None

with open(input_path, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)

        if p.get("type") == "table":
            if current:
                chunks.append(current)
                current = None

            for part in split_table(p["text"]):
                chunks.append({
                    "company": p["company"],
                    "year": p["year"],
                    "section": p["section"],
                    "ids": [p["id"]],
                    "type": "table",
                    "text": part,
                })
            continue

        if current and (
            p["section"] != current["section"]
            or len(current["text"]) + 1 + len(p["text"]) > MAX_CHARS
        ):
            chunks.append(current)
            current = None

        if current is None:
            current = {
                "company": p["company"],
                "year": p["year"],
                "section": p["section"],
                "ids": [p["id"]] if p["id"] else [],
                "text": p["text"],
            }
        else:
            current["text"] += "\n" + p["text"]
            if p["id"]:
                current["ids"].append(p["id"])

if current:
    chunks.append(current)

with open(output_path, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

avg_len = sum(len(c["text"]) for c in chunks) / len(chunks)
print(f"Chunks: {len(chunks)}, avg len: {avg_len}")
