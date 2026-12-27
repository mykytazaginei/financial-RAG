import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

def table_to_rows(table):
    res = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        row = []
        for cell in cells:
            text = " ".join(cell.get_text().split())
            span = int(cell.get("colspan", 1))  
            row.extend([text] * span)
        if row:
            res.append(row)
    return res

def rows_to_text(rows):
    header = rows[0]
    first_line = header[0] 
    result = []

    for row in rows[1:]:  
        line = row[0]    
    
        for col, val in zip(header[1:], row[1:]):  
            line += f" | {col}: {val}"            
        result.append(line)

    return "\n".join([first_line] + result)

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
table_count = 0
tags_to_find = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "table"]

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
            "type" : "text",
            "text": text
        })

    elif el.name == "table":
        rows = table_to_rows(el)
        if not rows:
            continue

        table_count += 1
        chunks.append({
            "company": "loreal",
            "year": 2025,
            "section": [item[1] for item in path_stack],
            "id": f"t_{table_count}",
            "type": "table",
            "text": rows_to_text(rows)
        })

with open(output_path, "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print(f"{len(chunks)} chunks -> {output_path}")