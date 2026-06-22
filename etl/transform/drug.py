from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "raw" / "drugs.json"
OUTPUT_FILE = BASE_DIR / "output" / "medications.json"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

normalized = []

for idx, drug in enumerate(data["drugs"], start=1):
    normalized.append({
        "id": f"MED{idx:05d}",
        "term": drug.strip(),
        "category": "Medication"
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(normalized, f, indent=2, ensure_ascii=False)

print(f"Normalized {len(normalized)} medications")