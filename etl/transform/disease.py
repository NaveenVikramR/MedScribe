from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "raw" / "disease.json"
OUTPUT_FILE = BASE_DIR / "output" / "diseases.json"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

normalized = []

for idx, item in enumerate(data, start=1):
    normalized.append({
        "id": f"DIS{idx:05d}",
        "term": item["disease"].strip(),
        "category": "Disease"
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(normalized, f, indent=2, ensure_ascii=False)

print(f"Normalized {len(normalized)} diseases")