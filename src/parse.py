import json
import re
from pathlib import Path
from bs4 import BeautifulSoup
  
def split_heading(text):
    match = re.match(r'^(\d+(?:\.\d+)*\.?)\s*(.+)$', text)
    if match:
        return match.group(1), match.group(2)
    return None, text

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data" / "raw" / "loreal" / "2025" / "loreal-2025-12-31-1-fr" / "reports" / "loreal-2025-12-31-1-fr.xhtml"
output_path = ROOT / "data" / "processed" / "loreal_2025.jsonl"

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(input_path, encoding="utf-8") as html:
    soup = BeautifulSoup(html, 'html.parser')

path_stack = []
chunks = []
tags_to_find = ["h1", "h2", "h3", "h4", "h5", "h6", "p"]

for el in soup.find_all(tags_to_find):
    text = " ".join(el.get_text().split())
    if not text:
        continue

    if el.name.startswith("h"):
        level = int(el.name[1])
        num, title = split_heading(text)
        display_title = f"{num} {title}" if num else title
        
        while path_stack and path_stack[-1][0] >= level:
            path_stack.pop()
            
        path_stack.append((level, display_title))

    elif el.name == "p":
        if el.find_parent("table"):
            continue
            
        chunks.append({
            "company": "loreal",
            "year": 2025,
            "section": [item[1] for item in path_stack],
            "id": el.get("id"),
            "text": text
        })

with open(output_path, "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print(f"{len(chunks)} chunks -> {output_path}")