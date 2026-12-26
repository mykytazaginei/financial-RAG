import json
from pathlib import Path
from answer import ask_rag

ROOT = Path(__file__).resolve().parents[1]
questions_path = ROOT / "eval" / "questions.jsonl"
output_path = ROOT / "eval" / "answers.jsonl"

questions = []
items = []

with open(questions_path, encoding="utf-8") as f:
     for line in f:
          questions.append(json.loads(line))

for q in questions:
    print(f"{q["id"]} {q["question"]}")
    response, sources, model = ask_rag(q["question"])
    context_ids = []
    for s in sources:
        context_ids.extend(s[0])
    current = {
        "id" : q["id"],
        "type" : q["type"],
        "question" : q["question"],
        "expected_answer" : q["expected_answer"], 
        "answer" : response,
        "relevant_ids" : q["relevant_ids"],
        "context_ids" : context_ids,
        "model" : model
    }

    items.append(current)


with open(output_path, "w", encoding="utf-8") as f:
    for i in items:
        f.write(json.dumps(i, ensure_ascii=False) + "\n")