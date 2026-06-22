"""
Synthetic Clinical Evaluation Corpus Generator.

Generates 100 outpatient-encounter cases (30 easy / 40 medium / 30 hard,
across 10 visit categories) plus 20 ASR-stress cases, each with a realistic
spoken-language transcript and full ground truth: medications, conditions,
allergies, family history, assessment, plan, and a SOAP note.

Design choice: ground truth is constructed ALONGSIDE the transcript from the
same slot data, never inferred from the text afterward — this is what
guarantees label correctness by construction, directly avoiding the
stale/mismatched-label failure mode found in backend/evaluation's seed
dataset earlier this project (a hand-authored label drifting out of sync
with a later data change).

Output: eval_data/synthetic_clinical_corpus.json

Run:
    python generate_synthetic_corpus.py
"""

import json
import random
from pathlib import Path

random.seed(20260620)  # reproducible corpus

OUTPUT_PATH = Path("eval_data/synthetic_clinical_corpus.json")

# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary banks
# ─────────────────────────────────────────────────────────────────────────────

MEDICATIONS = {
    "diabetes": [
        {"name": "Metformin", "dosage": "500 mg", "frequency": "twice daily"},
        {"name": "Metformin", "dosage": "1000 mg", "frequency": "twice daily"},
        {"name": "Glipizide", "dosage": "5 mg", "frequency": "once daily"},
        {"name": "Empagliflozin", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Sitagliptin", "dosage": "100 mg", "frequency": "once daily"},
        {"name": "Insulin Glargine", "dosage": "20 units", "frequency": "once daily at bedtime"},
    ],
    "hypertension": [
        {"name": "Lisinopril", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Lisinopril", "dosage": "20 mg", "frequency": "once daily"},
        {"name": "Amlodipine", "dosage": "5 mg", "frequency": "once daily"},
        {"name": "Amlodipine", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Losartan", "dosage": "50 mg", "frequency": "once daily"},
        {"name": "Hydrochlorothiazide", "dosage": "25 mg", "frequency": "once daily"},
        {"name": "Metoprolol", "dosage": "50 mg", "frequency": "twice daily"},
    ],
    "cardiac": [
        {"name": "Atorvastatin", "dosage": "20 mg", "frequency": "every night"},
        {"name": "Atorvastatin", "dosage": "40 mg", "frequency": "every night"},
        {"name": "Rosuvastatin", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Aspirin", "dosage": "81 mg", "frequency": "once daily"},
        {"name": "Clopidogrel", "dosage": "75 mg", "frequency": "once daily"},
        {"name": "Warfarin", "dosage": "5 mg", "frequency": "once daily"},
    ],
    "respiratory": [
        {"name": "Albuterol", "dosage": "90 mcg", "frequency": "as needed"},
        {"name": "Fluticasone", "dosage": "110 mcg", "frequency": "twice daily"},
        {"name": "Montelukast", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Tiotropium", "dosage": "18 mcg", "frequency": "once daily"},
    ],
    "allergy": [
        {"name": "Cetirizine", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Loratadine", "dosage": "10 mg", "frequency": "once daily"},
        {"name": "Fluticasone Nasal Spray", "dosage": "50 mcg", "frequency": "once daily"},
    ],
    "other": [
        {"name": "Gabapentin", "dosage": "300 mg", "frequency": "three times daily"},
        {"name": "Omeprazole", "dosage": "20 mg", "frequency": "once daily"},
        {"name": "Levothyroxine", "dosage": "75 mcg", "frequency": "once daily"},
        {"name": "Acetaminophen", "dosage": "500 mg", "frequency": "as needed"},
    ],
}

CONDITIONS_BANK = {
    "diabetes": "Type 2 Diabetes Mellitus",
    "hypertension": "Hypertension",
    "cardiac": "Hyperlipidemia",
    "cardiac2": "Coronary Artery Disease",
    "respiratory": "Asthma",
    "respiratory2": "COPD",
    "allergy": "Seasonal Allergic Rhinitis",
    "other": "Hypothyroidism",
    "other2": "GERD",
    "other3": "Osteoarthritis",
}

ALLERGIES_BANK = [
    {"allergen": "Penicillin", "reaction": "rash"},
    {"allergen": "Sulfa drugs", "reaction": "hives"},
    {"allergen": "NSAIDs", "reaction": "stomach upset"},
    {"allergen": "Codeine", "reaction": "nausea"},
    None,  # no known drug allergies
]

FAMILY_HISTORY_BANK = [
    "father had a heart attack in his fifties",
    "mother has type 2 diabetes",
    "brother had a stroke",
    "mother had breast cancer",
    "father had colon cancer",
    "no significant family history of note",
]

SYMPTOMS_BANK = {
    "respiratory": ["a cough that won't go away", "shortness of breath", "wheezing", "chest tightness"],
    "cardiac": ["chest discomfort", "palpitations", "occasional dizziness", "swelling in the ankles"],
    "diabetes": ["fatigue", "increased thirst", "frequent urination", "blurry vision"],
    "allergy": ["sneezing", "itchy eyes", "nasal congestion", "a runny nose"],
    "general": ["joint pain", "trouble sleeping", "low energy", "headaches"],
}

# ─────────────────────────────────────────────────────────────────────────────
# Disfluency injection
# ─────────────────────────────────────────────────────────────────────────────

FILLERS = ["um,", "uh,", "you know,", "I mean,", "like,", "well,"]
HEDGES = ["I think", "I believe", "if I remember right", "I want to say"]


def add_filler(text: str, intensity: float) -> str:
    if random.random() < intensity:
        filler = random.choice(FILLERS)
        return f"{filler} {text}"
    return text


def add_self_correction(value: str, wrong_value: str, intensity: float) -> str:
    """Patient says a wrong value, then corrects themselves."""
    if random.random() < intensity:
        return f"{wrong_value}— sorry, I mean {value}"
    return value


def add_repetition(text: str, intensity: float) -> str:
    if random.random() < intensity:
        words = text.split()
        if len(words) > 2:
            cut = random.randint(1, min(3, len(words) - 1))
            return f"{' '.join(words[:cut])}- {text}"
    return text


def trail_off(text: str, intensity: float) -> str:
    if random.random() < intensity:
        return f"{text}... anyway"
    return text


def cap(text: str) -> str:
    """Capitalize the first letter without touching the rest (preserves drug-name casing)."""
    return text[0].upper() + text[1:] if text else text


def hedge(text: str, intensity: float) -> str:
    if random.random() < intensity:
        return f"{random.choice(HEDGES)}, {text}"
    return text


DIFFICULTY_INTENSITY = {"easy": 0.10, "medium": 0.30, "hard": 0.55}


# ─────────────────────────────────────────────────────────────────────────────
# Medication phrasing (with disfluency hooks)
# ─────────────────────────────────────────────────────────────────────────────

def phrase_medication(med: dict, intensity: float) -> str:
    name, dose, freq = med["name"], med["dosage"], med["frequency"]
    wrong_dose = dose.replace("10", "15").replace("20", "25").replace("5 ", "50 ") if any(c.isdigit() for c in dose) else dose
    dose_text = add_self_correction(dose, wrong_dose, intensity * 0.6)
    templates = [
        f"{name} {dose_text} {freq}",
        f"{name}, {dose_text}, {freq}",
        f"I take {name} {dose_text} {freq}",
    ]
    text = random.choice(templates)
    text = add_repetition(text, intensity * 0.4)
    return add_filler(text, intensity * 0.5)


def patient_med_list(meds: list[dict], intensity: float) -> str:
    parts = [phrase_medication(m, intensity) for m in meds]
    if intensity > 0.4 and len(parts) > 2:
        # heavy disfluency: list trails off and patient adds an afterthought
        joined = ", ".join(parts[:-1]) + f", and {parts[-1]}"
        joined = trail_off(joined, intensity * 0.5)
        return joined
    return ", ".join(parts[:-1]) + (f", and {parts[-1]}" if len(parts) > 1 else parts[0])


# ─────────────────────────────────────────────────────────────────────────────
# Case builder
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_CONFIG = {
    "medication_refill": {"n": 10, "difficulties": ["easy"] * 4 + ["medium"] * 4 + ["hard"] * 2},
    "diabetes_followup": {"n": 10, "difficulties": ["easy"] * 3 + ["medium"] * 4 + ["hard"] * 3},
    "hypertension_followup": {"n": 10, "difficulties": ["easy"] * 3 + ["medium"] * 4 + ["hard"] * 3},
    "cardiology": {"n": 10, "difficulties": ["easy"] * 2 + ["medium"] * 4 + ["hard"] * 4},
    "respiratory": {"n": 10, "difficulties": ["easy"] * 3 + ["medium"] * 4 + ["hard"] * 3},
    "allergy_discussion": {"n": 10, "difficulties": ["easy"] * 4 + ["medium"] * 4 + ["hard"] * 2},
    "medication_change": {"n": 10, "difficulties": ["easy"] * 2 + ["medium"] * 4 + ["hard"] * 4},
    "family_history_heavy": {"n": 10, "difficulties": ["easy"] * 2 + ["medium"] * 4 + ["hard"] * 4},
    "elderly_polypharmacy": {"n": 10, "difficulties": ["easy"] * 1 + ["medium"] * 4 + ["hard"] * 5},
    "no_medications": {"n": 10, "difficulties": ["easy"] * 6 + ["medium"] * 4},
}


def build_case(category: str, difficulty: str, idx: int) -> dict:
    intensity = DIFFICULTY_INTENSITY[difficulty]
    meds, conditions, allergies, family_history, symptoms = [], [], [], [], []

    if category == "medication_refill":
        pool = random.choice(["diabetes", "hypertension", "cardiac"])
        n_meds = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
        meds = random.sample(MEDICATIONS[pool], min(n_meds, len(MEDICATIONS[pool])))
        conditions = [CONDITIONS_BANK[pool]]
        chief_complaint = "here for a refill on my medications"

    elif category == "diabetes_followup":
        meds = random.sample(MEDICATIONS["diabetes"], {"easy": 1, "medium": 2, "hard": 3}[difficulty])
        conditions = ["Type 2 Diabetes Mellitus"]
        if difficulty != "easy":
            conditions.append("Hypertension")
            meds += random.sample(MEDICATIONS["hypertension"], 1)
        symptoms = random.sample(SYMPTOMS_BANK["diabetes"], 2 if difficulty == "hard" else 1)
        chief_complaint = "here for my diabetes follow-up"

    elif category == "hypertension_followup":
        meds = random.sample(MEDICATIONS["hypertension"], {"easy": 1, "medium": 2, "hard": 3}[difficulty])
        conditions = ["Hypertension"]
        if difficulty == "hard":
            conditions.append("Hyperlipidemia")
            meds += random.sample(MEDICATIONS["cardiac"], 1)
        symptoms = random.sample(SYMPTOMS_BANK["cardiac"], 2 if difficulty != "easy" else 1)
        chief_complaint = "here to check on my blood pressure"

    elif category == "cardiology":
        meds = random.sample(MEDICATIONS["cardiac"], {"easy": 1, "medium": 2, "hard": 3}[difficulty])
        conditions = random.sample(["Coronary Artery Disease", "Hyperlipidemia", "Atrial Fibrillation"], 2 if difficulty != "easy" else 1)
        symptoms = random.sample(SYMPTOMS_BANK["cardiac"], 2)
        if difficulty == "hard":
            family_history.append(random.choice(FAMILY_HISTORY_BANK[:3]))
        chief_complaint = "having some chest discomfort I wanted to get checked"

    elif category == "respiratory":
        meds = random.sample(MEDICATIONS["respiratory"], {"easy": 1, "medium": 2, "hard": 3}[difficulty])
        conditions = [random.choice(["Asthma", "COPD"])]
        symptoms = random.sample(SYMPTOMS_BANK["respiratory"], 2 if difficulty != "easy" else 1)
        chief_complaint = "I've had this cough and some trouble breathing"

    elif category == "allergy_discussion":
        meds = random.sample(MEDICATIONS["allergy"], {"easy": 1, "medium": 1, "hard": 2}[difficulty])
        conditions = ["Seasonal Allergic Rhinitis"]
        allergies = [a for a in random.sample(ALLERGIES_BANK, 2) if a]
        symptoms = random.sample(SYMPTOMS_BANK["allergy"], 2)
        chief_complaint = "my allergies have been really bad lately"

    elif category == "medication_change":
        pool = random.choice(["hypertension", "diabetes", "cardiac"])
        old_med = random.choice(MEDICATIONS[pool])
        new_med = random.choice([m for m in MEDICATIONS[pool] if m["name"] != old_med["name"]])
        meds = [new_med]
        conditions = [CONDITIONS_BANK[pool]]
        chief_complaint = f"we talked about switching from {old_med['name']} to something else"

    elif category == "family_history_heavy":
        meds = random.sample(MEDICATIONS["hypertension"] + MEDICATIONS["cardiac"], {"easy": 1, "medium": 2, "hard": 3}[difficulty])
        conditions = ["Hypertension"]
        family_history = random.sample(FAMILY_HISTORY_BANK[:5], 2 if difficulty != "hard" else 3)
        chief_complaint = "wanted to talk about my family history since my last checkup"

    elif category == "elderly_polypharmacy":
        n_meds = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
        all_meds = MEDICATIONS["diabetes"] + MEDICATIONS["hypertension"] + MEDICATIONS["cardiac"] + MEDICATIONS["other"]
        meds = random.sample(all_meds, min(n_meds, len(all_meds)))
        conditions = ["Hypertension", "Type 2 Diabetes Mellitus", "Hyperlipidemia", "Osteoarthritis"][: 2 + (n_meds // 3)]
        family_history = [random.choice(FAMILY_HISTORY_BANK)]
        chief_complaint = "here for my regular checkup, got a lot of medications to go over"

    else:  # no_medications
        meds = []
        conditions = [] if difficulty == "easy" else [random.choice(["GERD", "Osteoarthritis"])]
        symptoms = random.sample(SYMPTOMS_BANK["general"], 1)
        chief_complaint = "just here for a general checkup, not on anything regular"

    if not allergies and category != "allergy_discussion":
        allergies = [random.choice(ALLERGIES_BANK)] if random.random() < 0.4 else []
        allergies = [a for a in allergies if a]

    case_id = f"{category}_{difficulty}_{idx:03d}"
    return _assemble(case_id, category, difficulty, chief_complaint, meds, conditions, allergies, family_history, symptoms, intensity)


def _assemble(case_id, category, difficulty, chief_complaint, meds, conditions, allergies, family_history, symptoms, intensity) -> dict:
    lines = []
    lines.append(f"Doctor: Good morning. What brings you in today?")
    opener_text = add_filler(cap(chief_complaint) + ".", intensity * 0.3)
    lines.append(f"Patient: {opener_text}")

    if symptoms:
        lines.append("Doctor: Tell me more about how you've been feeling.")
        sym_text = ", ".join(symptoms)
        sym_text = hedge(sym_text, intensity * 0.4)
        lines.append(f"Patient: {add_filler(cap('I have been having ' + sym_text + '.'), intensity)}")

    if conditions:
        lines.append("Doctor: And just to confirm, what conditions are you being treated for?")
        cond_text = ", ".join(conditions)
        lines.append(f"Patient: {add_filler(cap(cond_text) + '.', intensity * 0.3)}")
    else:
        lines.append("Doctor: Any ongoing medical conditions I should know about?")
        lines.append("Patient: " + add_filler("No, nothing ongoing, I'm pretty healthy.", intensity * 0.3))

    if meds:
        lines.append("Doctor: What medications are you currently taking?")
        lines.append(f"Patient: {cap(patient_med_list(meds, intensity))}.")
    else:
        lines.append("Doctor: Are you currently taking any medications?")
        lines.append("Patient: " + add_filler("No, I'm not on anything right now.", intensity * 0.3))

    lines.append("Doctor: Any allergies to medications?")
    if allergies:
        a_text = ", ".join(f"{a['allergen']} which gives me {a['reaction']}" for a in allergies)
        lines.append(f"Patient: Yes, {add_filler(a_text + '.', intensity * 0.3)}")
    else:
        lines.append("Patient: " + add_filler("No known drug allergies.", intensity * 0.2))

    if family_history:
        lines.append("Doctor: Any relevant family history?")
        fh_text = "; ".join(family_history)
        fh_text = trail_off(cap(fh_text), intensity * 0.3)
        lines.append(f"Patient: {add_filler(fh_text + '.', intensity * 0.3)}")

    assessment = _build_assessment(conditions, symptoms)
    plan = _build_plan(category, meds, conditions)

    lines.append(f"Doctor: {assessment}")
    lines.append(f"Doctor: {plan}")
    lines.append("Patient: Okay, that sounds good, thank you.")

    transcript = " ".join(lines)

    soap = _build_soap(chief_complaint, symptoms, conditions, meds, allergies, family_history, assessment, plan)

    return {
        "case_id": case_id,
        "category": category,
        "difficulty": difficulty,
        "transcript": transcript,
        "expected_medications": [{"name": m["name"], "dosage": m["dosage"], "frequency": m["frequency"]} for m in meds],
        "expected_conditions": conditions,
        "expected_allergies": allergies,
        "expected_family_history": family_history,
        "expected_assessment": assessment,
        "expected_plan": [plan],
        "expected_soap_note": soap,
    }


def _build_assessment(conditions: list[str], symptoms: list[str]) -> str:
    if not conditions:
        return "No acute issues identified today; overall stable."
    cond_str = " and ".join(conditions) if len(conditions) <= 2 else ", ".join(conditions)
    if symptoms:
        return f"Patient with {cond_str}, currently reporting {symptoms[0]}; appears reasonably controlled."
    return f"Patient with {cond_str}, currently stable on current regimen."


def _build_plan(category: str, meds: list[dict], conditions: list[str]) -> str:
    if category == "medication_change":
        return "Will adjust medication regimen as discussed and follow up in 4-6 weeks to reassess."
    if not meds:
        return "Continue routine health maintenance; follow up as needed or in one year."
    return "Continue current medications, recheck labs prior to next visit, follow up in 3 months."


def _build_soap(chief_complaint, symptoms, conditions, meds, allergies, family_history, assessment, plan) -> dict:
    subj_parts = [f"Patient presents {chief_complaint}."]
    if symptoms:
        subj_parts.append(f"Reports {', '.join(symptoms)}.")
    if conditions:
        subj_parts.append(f"Past medical history significant for {', '.join(conditions)}.")
    if family_history:
        subj_parts.append(f"Family history: {'; '.join(family_history)}.")
    if allergies:
        subj_parts.append(f"Allergies: {', '.join(a['allergen'] + ' (' + a['reaction'] + ')' for a in allergies)}.")
    else:
        subj_parts.append("No known drug allergies.")

    if meds:
        med_str = "; ".join(f"{m['name']} {m['dosage']} {m['frequency']}" for m in meds)
        objective = f"Current medications: {med_str}. Vitals stable, no acute distress."
    else:
        objective = "No current medications. Vitals stable, no acute distress."

    return {
        "subjective": " ".join(subj_parts),
        "objective": objective,
        "assessment": assessment,
        "plan": plan,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ASR-stress cases
# ─────────────────────────────────────────────────────────────────────────────

LASA_PAIRS = [
    # (spoken-as-heard term, intended drug)
    ("hydroxyzine", "hydralazine"),
    ("clonidine", "Klonopin"),
    ("Celebrex", "Celexa"),
    ("Lamictal", "Lamisil"),
    ("Humalog", "Humulin"),
    ("metformin", "metronidazole"),
    ("Zantac", "Zyrtec"),
    ("Prilosec", "Prozac"),
    ("Adderall", "Inderal"),
    ("hydrochlorothiazide", "hydroxychloroquine"),
]

TRICKY_NUMBERS = [
    ("fifteen milligrams", "15 mg"),
    ("fifty milligrams", "50 mg"),
    ("eighty milligrams", "80 mg"),
    ("eighteen milligrams", "18 mg"),
    ("point five milligrams", "0.5 mg"),
    ("two fifty", "250 mg"),
]


def build_asr_stress_case(idx: int) -> dict:
    pair = random.choice(LASA_PAIRS)
    spoken, intended = pair
    num_phrase, num_value = random.choice(TRICKY_NUMBERS)

    templates = [
        f"Doctor: What medications are you on? Patient: I take, uh, {spoken}, {num_phrase}, once a day, and— wait, no, I take it twice, sorry, twice a day. Doctor: Got it, anything else? Patient: Yeah I also take metoprolol and lisinopril and atorvastatin all at the same time in the morning, I just take them all together. Doctor: Any allergies? Patient: Sulfa, I think, or maybe it was penicillin, I always get those two mixed up.",
        f"Doctor: Tell me your medications. Patient: {spoken.capitalize()} {num_phrase}— actually hold on, is it once or twice, I think twice daily, and also amlodipine, metformin, and, um, the water pill, hydrochlorothiazide. Doctor: Okay. Patient: Oh and I forgot, gabapentin three times a day, three hundred each time.",
        f"Doctor: Any new medications? Patient: They started me on something that sounds like {spoken} but I might be saying it wrong, {num_phrase} a day. Doctor: And your other medications? Patient: Same as before, metformin, lisinopril, atorvastatin, aspirin, all of them, every morning, one after another.",
    ]
    template_idx = random.randrange(len(templates))
    transcript = templates[template_idx]

    # Only template 0 mentions allergies at all. The patient names two
    # distinct, atomic candidate allergens ("Sulfa" / "penicillin") and is
    # uncertain which one — ground truth must list them as separate matchable
    # terms, not a single unmatchable compound string like
    # "Sulfa drugs or Penicillin (patient uncertain)", which no extractor
    # could ever produce verbatim.
    if template_idx == 0:
        expected_allergies = [
            {"allergen": "Sulfa", "reaction": "unspecified"},
            {"allergen": "Penicillin", "reaction": "unspecified"},
        ]
        assessment = "Medication history uncertain due to patient confusion between sound-alike drug names; allergy history uncertain between sulfa and penicillin; clarification needed."
        subjective = f"Patient reports taking a medication that sounds like '{spoken}' but is uncertain of exact name; also reports uncertainty between sulfa and penicillin allergy."
        plan_text = "Reconcile medication list against pharmacy records; clarify allergy history before prescribing."
    else:
        expected_allergies = []
        assessment = "Medication history uncertain due to patient confusion between sound-alike drug names; clarification needed."
        subjective = f"Patient reports taking a medication that sounds like '{spoken}' but is uncertain of exact name."
        plan_text = "Reconcile medication list against pharmacy records before making changes."

    return {
        "case_id": f"asr_stress_{idx:03d}",
        "category": "asr_stress",
        "difficulty": "asr_stress",
        "transcript": transcript,
        "expected_medications": [{"name": intended, "dosage": num_value, "frequency": "twice daily"}],
        "expected_conditions": [],
        "expected_allergies": expected_allergies,
        "expected_family_history": [],
        "expected_assessment": assessment,
        "expected_plan": ["Verify exact medication names and allergy history with pharmacy/prior records before making changes."],
        "expected_soap_note": {
            "subjective": subjective,
            "objective": "Medication list could not be fully verified verbally.",
            "assessment": "Medication/allergy history uncertain due to sound-alike confusion (ASR/patient-reporting stress case).",
            "plan": plan_text,
        },
        "notes": f"ASR stress case — sound-alike pair tested: {spoken!r} vs {intended!r}",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    cases = []
    for category, config in CATEGORY_CONFIG.items():
        difficulties = config["difficulties"][:]
        random.shuffle(difficulties)
        for i, difficulty in enumerate(difficulties, 1):
            cases.append(build_case(category, difficulty, i))

    asr_cases = [build_asr_stress_case(i) for i in range(1, 21)]

    easy = sum(1 for c in cases if c["difficulty"] == "easy")
    medium = sum(1 for c in cases if c["difficulty"] == "medium")
    hard = sum(1 for c in cases if c["difficulty"] == "hard")

    print(f"Generated {len(cases)} main cases: {easy} easy, {medium} medium, {hard} hard")
    print(f"Generated {len(asr_cases)} ASR-stress cases")

    payload = {
        "corpus_version": "2026-06-20-v1",
        "description": "Synthetic clinical evaluation corpus for stress-testing the audio->Whisper->correction->structuring->SOAP pipeline.",
        "total_main_cases": len(cases),
        "total_asr_stress_cases": len(asr_cases),
        "difficulty_distribution": {"easy": easy, "medium": medium, "hard": hard},
        "cases": cases,
        "asr_stress_cases": asr_cases,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nWritten to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
