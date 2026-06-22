"""
ARCHIVED — one-time data patch, already applied to the live database/eval data. Not meant to be re-run; kept for provenance. Relative paths assume the old repo-root layout.

One-time curation pass: add commonly prescribed drugs missing from the
dictionary (found via audit_drug_coverage.py) to finaldata/medications.json
and finaldata/medical_knowledge.json, using the existing schema
({"id": "MED#####", "term": ..., "category": "Medication"}).

Continues the existing MED##### ID sequence. Idempotent — skips any term
that already exists (case-insensitive) in medications.json.
"""

import json
from pathlib import Path

MEDICATIONS_PATH = Path(__file__).parent / "finaldata" / "medications.json"
KNOWLEDGE_PATH = Path(__file__).parent / "finaldata" / "medical_knowledge.json"

# Curated from audit_drug_coverage.py's "MISSING" list, plus Albuterol and
# Digoxin (originally miscounted as "found" via false-positive substring
# matches against Levalbuterol and Digoxin Immune Fab — different drugs).
NEW_DRUGS = [
    "Atorvastatin", "Levothyroxine", "Losartan", "Gabapentin", "Simvastatin",
    "Montelukast", "Escitalopram", "Rosuvastatin", "Bupropion", "Trazodone",
    "Tamsulosin", "Citalopram", "Duloxetine", "Meloxicam", "Clopidogrel",
    "Insulin Glargine", "Pravastatin", "Amoxicillin", "Azithromycin",
    "Clonazepam", "Alprazolam", "Lorazepam", "Allopurinol", "Spironolactone",
    "Glipizide", "Ezetimibe", "Warfarin", "Apixaban", "Rivaroxaban",
    "Diltiazem", "Verapamil", "Methylprednisolone", "Ciprofloxacin",
    "Clindamycin", "Metronidazole", "Penicillin", "Aspirin", "Diclofenac",
    "Celecoxib", "Morphine", "Fentanyl", "Quetiapine", "Aripiprazole",
    "Olanzapine", "Lithium", "Lamotrigine", "Levetiracetam",
    "Carbamazepine", "Insulin Lispro", "Semaglutide", "Empagliflozin",
    "Dapagliflozin", "Glimepiride", "Pioglitazone", "Linagliptin",
    "Loratadine", "Fexofenadine", "Hydroxyzine", "Ondansetron",
    "Methocarbamol", "Ipratropium", "Tiotropium", "Salmeterol",
    "Insulin Detemir", "Atenolol", "Propranolol", "Bisoprolol",
    "Hydralazine", "Nifedipine", "Felodipine", "Ramipril", "Enalapril",
    "Quinapril", "Olmesartan", "Irbesartan", "Candesartan", "Amiodarone",
    "Sotalol", "Isosorbide Mononitrate", "Niacin", "Fenofibrate",
    "Gemfibrozil", "Methotrexate", "Hydroxychloroquine", "Sulfasalazine",
    "Azathioprine", "Mycophenolate", "Finasteride", "Tadalafil",
    "Sildenafil", "Oxybutynin", "Mirabegron", "Solifenacin",
    "Albuterol", "Digoxin",
]


def main() -> None:
    with open(MEDICATIONS_PATH, encoding="utf-8") as f:
        medications = json.load(f)
    with open(KNOWLEDGE_PATH, encoding="utf-8") as f:
        knowledge = json.load(f)

    existing_terms = {m["term"].lower() for m in medications}
    max_num = max(int(m["id"].replace("MED", "")) for m in medications)

    new_entries = []
    next_num = max_num + 1
    for drug in NEW_DRUGS:
        if drug.lower() in existing_terms:
            print(f"  SKIP (already present): {drug}")
            continue
        entry = {
            "id": f"MED{next_num:05d}",
            "term": drug,
            "category": "Medication",
        }
        new_entries.append(entry)
        existing_terms.add(drug.lower())
        next_num += 1

    print(f"\nAdding {len(new_entries)} new medication entries "
          f"(MED{max_num+1:05d}–MED{next_num-1:05d})")

    medications.extend(new_entries)
    knowledge.extend(new_entries)

    with open(MEDICATIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(medications, f, indent=2, ensure_ascii=False)
    with open(KNOWLEDGE_PATH, "w", encoding="utf-8") as f:
        json.dump(knowledge, f, indent=2, ensure_ascii=False)

    print(f"medications.json: {len(medications)} total records")
    print(f"medical_knowledge.json: {len(knowledge)} total records")


if __name__ == "__main__":
    main()
