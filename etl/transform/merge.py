from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent

MEDICATIONS_FILE = BASE_DIR / "output" / "medications.json"
DISEASES_FILE = BASE_DIR / "output" / "diseases.json"
TREATMENTS_FILE = BASE_DIR / "output" / "treatments.json"

OUTPUT_FILE = BASE_DIR / "output" / "medical_knowledge.json"


def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


medications = load_json(MEDICATIONS_FILE)
diseases = load_json(DISEASES_FILE)
treatments = load_json(TREATMENTS_FILE)

medical_knowledge = (
    medications +
    diseases +
    treatments
)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(medical_knowledge, f, indent=2, ensure_ascii=False)

print("Merge completed successfully!")
print(f"Medications: {len(medications)}")
print(f"Diseases: {len(diseases)}")
print(f"Treatments: {len(treatments)}")
print(f"Total Records: {len(medical_knowledge)}")
print(f"Output: {OUTPUT_FILE}")