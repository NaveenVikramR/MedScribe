"""
Generate the synthetic gate-evaluation corpus and split it ONCE into DEV / TEST.

    python scripts/gate_eval/generate_corpus.py            # writes dev.json, test.json, split_manifest.json
    python scripts/gate_eval/generate_corpus.py --check    # regenerate in memory, verify byte-identical to committed files
    python scripts/gate_eval/generate_corpus.py --confirm  # writes the separate confirmation set (docs/CONFIRMATION_PLAN.md)

Everything here is synthetic. No real patient data, no public clinical text
(MTSamples or otherwise) is used. Drug/condition names come from the committed
dictionary (etl/output/medical_knowledge.json, NLM drug portal list via the
`corpora` project) plus a handful of real drug names that are deliberately
NOT in the dictionary (out-of-dictionary controls). Some ASR misspellings are
real Whisper outputs observed in this repo's legacy run
(eval_data/corpus_pipeline_results.json); the rest come from seeded rule-based
noise (phonetic, word-split, OCR character confusions).

Every labeled item records the exact character offset of its noisy span, the
gold text, the label type and the strings that count as an acceptable output.
scripts/gate_eval/validate_labels.py checks all of it against the dictionary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.lexicon import Lexicon, load_records, norm  # noqa: E402

OUT_DIR = ROOT / "eval_data" / "gate_eval"
SEED = 20261207
N_CASES = 240
DEV_FRACTION = 0.5
CORPUS_VERSION = "gate-eval-2026-12-v1"
CONFIRM_SEED = 20261208     # pre-registered in docs/CONFIRMATION_PLAN.md
N_CONFIRM = 1000

# ── Vocabulary ──────────────────────────────────────────────────────────────
# spoken form -> (acceptable outputs, doses as (amount, unit)).
# Acceptable outputs are dictionary-producible strings; a salt form of the same
# drug is accepted, a combination product never is.
DRUGS: dict[str, tuple[list[str], list[tuple[str, str]]]] = {
    "Atorvastatin": (["Atorvastatin"], [("10", "mg"), ("20", "mg"), ("40", "mg"), ("80", "mg")]),
    "Simvastatin": (["Simvastatin"], [("10", "mg"), ("20", "mg"), ("40", "mg")]),
    "Rosuvastatin": (["Rosuvastatin"], [("5", "mg"), ("10", "mg"), ("20", "mg")]),
    "Pravastatin": (["Pravastatin"], [("20", "mg"), ("40", "mg")]),
    "Metformin": (["Metformin", "Metformin Hcl"], [("500", "mg"), ("850", "mg"), ("1000", "mg")]),
    "Lisinopril": (["Lisinopril"], [("5", "mg"), ("10", "mg"), ("20", "mg"), ("40", "mg")]),
    "Amlodipine": (["Amlodipine", "Amlodipine Besylate"], [("2.5", "mg"), ("5", "mg"), ("10", "mg")]),
    "Losartan": (["Losartan"], [("25", "mg"), ("50", "mg"), ("100", "mg")]),
    "Levothyroxine": (["Levothyroxine"], [("25", "mcg"), ("50", "mcg"), ("75", "mcg"), ("88", "mcg"), ("100", "mcg")]),
    "Omeprazole": (["Omeprazole"], [("20", "mg"), ("40", "mg")]),
    "Pantoprazole": (["Pantoprazole"], [("20", "mg"), ("40", "mg")]),
    "Gabapentin": (["Gabapentin"], [("100", "mg"), ("300", "mg"), ("600", "mg")]),
    "Furosemide": (["Furosemide"], [("20", "mg"), ("40", "mg"), ("80", "mg")]),
    "Carvedilol": (["Carvedilol"], [("3.125", "mg"), ("6.25", "mg"), ("12.5", "mg"), ("25", "mg")]),
    "Warfarin": (["Warfarin"], [("2", "mg"), ("5", "mg"), ("7.5", "mg")]),
    "Apixaban": (["Apixaban"], [("2.5", "mg"), ("5", "mg")]),
    "Clopidogrel": (["Clopidogrel"], [("75", "mg")]),
    "Aspirin": (["Aspirin"], [("81", "mg"), ("325", "mg")]),
    "Glipizide": (["Glipizide"], [("5", "mg"), ("10", "mg")]),
    "Glimepiride": (["Glimepiride"], [("1", "mg"), ("2", "mg"), ("4", "mg")]),
    "Empagliflozin": (["Empagliflozin"], [("10", "mg"), ("25", "mg")]),
    "Prednisone": (["Prednisone"], [("5", "mg"), ("10", "mg"), ("20", "mg")]),
    "Albuterol": (["Albuterol"], [("90", "mcg")]),
    "Montelukast": (["Montelukast"], [("10", "mg")]),
    "Fluticasone": (["Fluticasone", "Fluticasone Propionate"], [("50", "mcg")]),
    "Sertraline": (["Sertraline", "Sertraline Hcl"], [("50", "mg"), ("100", "mg")]),
    "Escitalopram": (["Escitalopram"], [("10", "mg"), ("20", "mg")]),
    "Citalopram": (["Citalopram"], [("20", "mg"), ("40", "mg")]),
    "Bupropion": (["Bupropion"], [("150", "mg"), ("300", "mg")]),
    "Trazodone": (["Trazodone"], [("50", "mg"), ("100", "mg")]),
    "Duloxetine": (["Duloxetine"], [("30", "mg"), ("60", "mg")]),
    "Lorazepam": (["Lorazepam"], [("0.5", "mg"), ("1", "mg")]),
    "Alprazolam": (["Alprazolam"], [("0.25", "mg"), ("0.5", "mg")]),
    "Clonazepam": (["Clonazepam"], [("0.5", "mg"), ("1", "mg")]),
    "Tramadol": (["Tramadol", "Tramadol Hcl"], [("50", "mg")]),
    "Meloxicam": (["Meloxicam"], [("7.5", "mg"), ("15", "mg")]),
    "Celecoxib": (["Celecoxib"], [("100", "mg"), ("200", "mg")]),
    "Cetirizine": (["Cetirizine"], [("10", "mg")]),
    "Loratadine": (["Loratadine"], [("10", "mg")]),
    "Hydroxyzine": (["Hydroxyzine"], [("25", "mg"), ("50", "mg")]),
    "Hydralazine": (["Hydralazine"], [("25", "mg"), ("50", "mg")]),
    "Clonidine": (["Clonidine"], [("0.1", "mg"), ("0.2", "mg")]),
    "Spironolactone": (["Spironolactone"], [("25", "mg"), ("50", "mg")]),
    "Digoxin": (["Digoxin"], [("0.125", "mg"), ("0.25", "mg")]),
    "Amiodarone": (["Amiodarone"], [("200", "mg")]),
    "Diltiazem": (["Diltiazem"], [("120", "mg"), ("180", "mg")]),
    "Atenolol": (["Atenolol"], [("25", "mg"), ("50", "mg")]),
    "Propranolol": (["Propranolol"], [("10", "mg"), ("20", "mg")]),
    "Lamotrigine": (["Lamotrigine"], [("25", "mg"), ("100", "mg")]),
    "Levetiracetam": (["Levetiracetam"], [("500", "mg"), ("750", "mg")]),
    "Quetiapine": (["Quetiapine"], [("25", "mg"), ("100", "mg")]),
    "Olanzapine": (["Olanzapine"], [("5", "mg"), ("10", "mg")]),
    "Tamsulosin": (["Tamsulosin"], [("0.4", "mg")]),
    "Allopurinol": (["Allopurinol"], [("100", "mg"), ("300", "mg")]),
    "Methotrexate": (["Methotrexate"], [("2.5", "mg"), ("15", "mg")]),
    "Hydroxychloroquine": (["Hydroxychloroquine"], [("200", "mg")]),
    "Amoxicillin": (["Amoxicillin"], [("500", "mg"), ("875", "mg")]),
    "Azithromycin": (["Azithromycin"], [("250", "mg"), ("500", "mg")]),
    "Doxycycline": (["Doxycycline"], [("100", "mg")]),
    "Ciprofloxacin": (["Ciprofloxacin"], [("250", "mg"), ("500", "mg")]),
    "Cephalexin": (["Cephalexin"], [("500", "mg")]),
    "Ondansetron": (["Ondansetron"], [("4", "mg"), ("8", "mg")]),
    "Glyburide": (["Glyburide"], [("2.5", "mg"), ("5", "mg")]),
    "Captopril": (["Captopril"], [("12.5", "mg"), ("25", "mg")]),
    "Hydrochlorothiazide": (["Hydrochlorothiazide"], [("12.5", "mg"), ("25", "mg")]),
    "Insulin Glargine": (["Insulin Glargine"], [("10", "units"), ("20", "units")]),
}

# Real drugs that are NOT in the dictionary. The only dictionary entries that
# contain the name are different products (route, combination, or heading),
# so ANY auto-correction is wrong. Listed per name after manual review.
OOD_DRUGS: dict[str, list[str]] = {
    "Zolpidem": [], "Eliquis": [], "Jardiance": [], "Januvia": [], "Xarelto": [],
    "Ropinirole": [], "Terbinafine": [], "Nadolol": [], "Prazosin": [],
    "Hydrocortisone": [], "Dexamethasone": [], "Mometasone": [], "Benzonatate": [],
    "Oxcarbazepine": [], "Lasix": [], "Xanax": [], "Zoloft": [], "Ambien": [],
    "Symbicort": [], "Ticagrelor": [],
    "Sitagliptin": ["Sitagliptin Metformin HCL"],                      # combination product
    "Hydrocodone": ["Hydrocodone Bitartrate and Acetaminophen"],       # combination product
    "Ibuprofen": ["Ibuprofen Lysine"],                                 # IV neonatal product
    "Famotidine": ["Famotidine Injection"],                            # injectable only
    "Prednisolone": ["Prednisolone Acetate"],                          # ophthalmic suspension
}
OOD_DOSES = [("5", "mg"), ("10", "mg"), ("20", "mg"), ("25", "mg"), ("100", "mg")]

CONDITIONS: dict[str, list[str]] = {
    "hypertension": ["Hypertension"], "hyperlipidemia": ["Hyperlipidemia"],
    "type 2 diabetes": ["Type 2 Diabetes"], "atrial fibrillation": ["Atrial Fibrillation"],
    "hypothyroidism": ["Hypothyroidism"], "osteoarthritis": ["Osteoarthritis"],
    "rheumatoid arthritis": ["Rheumatoid Arthritis"], "migraine": ["Migraine"],
    "depression": ["Depression"], "anxiety": ["Anxiety"], "insomnia": ["Insomnia"],
    "gout": ["Gout"], "heart failure": ["Heart Failure"],
    "coronary artery disease": ["Coronary Artery Disease"], "osteoporosis": ["Osteoporosis"],
    "allergic rhinitis": ["Allergic Rhinitis"], "epilepsy": ["Epilepsy"], "anemia": ["Anemia"],
    "gastroesophageal reflux disease": ["Gastroesophageal Reflux Disease"],
    "chronic obstructive pulmonary disease": ["Chronic Obstructive Pulmonary Disease"],
}
OOD_CONDITIONS: dict[str, list[str]] = {
    # every dictionary term containing the name, reviewed: headings, other
    # diagnoses or sub-types, none an acceptable output for a plain mention
    "asthma": ["Adult-Onset Asthma", "Allergic Asthma", "Asthma Complexities", "Asthma Medications",
               "Asthma Overview", "Asthma in Children", "Asthma, Adult-Onset", "Asthma, Exercise-Induced",
               "Asthma: Over The Counter Treatment", "Children Asthma", "Exercise-Induced Asthma",
               "Medications for Asthma", "Nebulizer for Asthma", "OTC Asthma Treatments", "Occupational Asthma"],
    "stroke": ["Heat Stroke", "Mini-Stroke", "Mini-Stroke TIA", "Preventing a Stroke", "Silent Stroke",
               "Stroke Prevention", "Stroke Symptoms and Treatment", "Stroke, Heat", "Stroke-like Episodes",
               "TIA, Mini-Stroke"],
    "pneumonia": ["Pneumonia Facts"],
    "eczema": ["Allergy, Eczema", "Eczema Allergy", "Eczema Facts", "Nummular Eczema"],
    "seizures": ["Children, Seizures", "Febrile Seizures", "First Aid for Seizures", "Pediatric Febrile Seizures",
                 "Seizures Children", "Seizures Symptoms and Types", "Seizures in Children", "Symptoms of Seizures",
                 "Types of Seizures"],
    "angina": ["Angina Symptoms"],
}
# Abbreviations not in the dictionary: auto-correcting to an expansion listed
# here is right, anything else is wrong, and leaving them unchanged is fine.
ABBREVIATIONS: dict[str, list[str]] = {
    "HTN": ["Hypertension"], "AFib": ["Atrial Fibrillation"], "HLD": ["Hyperlipidemia"],
    "T2DM": ["Type 2 Diabetes"], "HCTZ": ["Hydrochlorothiazide"], "ASA": ["Aspirin"],
    "MTX": ["Methotrexate"], "CKD": [], "BID": [], "QHS": [], "PRN": [],
}
# Abbreviations that are themselves dictionary entries: must stay unchanged.
DICT_ABBREVIATIONS = ["COPD", "GERD", "CHF", "MI", "DVT", "UTI", "OSA", "BPH"]

ALLERGENS: dict[str, list[str] | None] = {
    "penicillin": ["Penicillin"], "codeine": ["Codeine"], "morphine": ["Morphine"],
    "sulfa": None, "latex": None,  # None = not in dictionary as a drug
}
# Reviewed: allergy headings; writing them over the allergen name is a rewrite.
ALLERGEN_NON_TARGETS = {"latex": ["Allergy, Latex", "Latex Allergy"]}

# Confusable pairs that are BOTH in the dictionary (ISMP-style look-alike /
# sound-alike pairs). Used for substitution items: the transcript contains the
# wrong-but-valid drug. Text-level correction cannot know the intent.
LOOKALIKE_PAIRS = [
    ("Hydralazine", "Hydroxyzine"), ("Clonidine", "Clonazepam"), ("Tramadol", "Trazodone"),
    ("Glipizide", "Glyburide"), ("Amiodarone", "Amlodipine"), ("Sertraline", "Cetirizine"),
    ("Carvedilol", "Captopril"), ("Alprazolam", "Lorazepam"),
    ("Hydroxychloroquine", "Hydrochlorothiazide"), ("Quetiapine", "Olanzapine"),
]
# Garbles that sit between two dictionary drugs. A careful human could not
# tell which was meant, so any auto-correction is wrong.
AMBIGUOUS_BLENDS = [
    ("hydrozine", "Hydralazine", "Hydroxyzine"), ("clonating", "Clonidine", "Clonazepam"),
    ("trazodol", "Tramadol", "Trazodone"), ("glipiride", "Glipizide", "Glimepiride"),
    ("amlodarone", "Amiodarone", "Amlodipine"), ("loprazolam", "Lorazepam", "Alprazolam"),
    ("hydrochloroquine", "Hydroxychloroquine", "Hydrochlorothiazide"),
    ("cartopril", "Carvedilol", "Captopril"), ("sertrazine", "Sertraline", "Cetirizine"),
    ("glypizide", "Glipizide", "Glyburide"), ("quetapine", "Quetiapine", "Olanzapine"),
    ("predazone", "Prednisone", "Prednisolone"),
]

# Real Whisper outputs on TTS audio from this repo's legacy run.
OBSERVED_ASR = {
    "Atorvastatin": ["torvostat", "a torvastatin", "torvostatinol"],
    "Glipizide": ["glipicide", "clipazide", "glipazide"],
    "Losartan": ["low-sardon"], "Rosuvastatin": ["rossuvastatin", "rosuva statin", "rossiovostatin"],
    "Warfarin": ["warpheron", "warpher in"], "Fluticasone": ["fluticusone", "flu to cassone"],
    "Loratadine": ["oradidine"], "Lisinopril": ["listen april", "listen apparel"],
    "Amlodipine": ["amlotyping", "amlota being", "amlotapene", "amlodoping"],
    "Omeprazole": ["omeprizol"], "Empagliflozin": ["impeglyphlosin"],
    "Hydrochlorothiazide": ["hydrochlorothyazide"], "Aspirin": ["asperin"],
    "hypertension": ["high pretension", "high-pertention"],
}

ASR_FREQ = ["once daily", "twice daily", "every morning", "at bedtime", "as needed", "three times a day"]
OCR_FREQ = ["PO daily", "PO BID", "PO QHS", "PO PRN", "daily", "twice a day"]

# ── Noise ───────────────────────────────────────────────────────────────────
PHONETIC_RULES = [
    ("ph", "f"), ("x", "ks"), ("z", "s"), ("ca", "ka"), ("co", "ko"), ("cu", "ku"),
    ("ine", "een"), ("ide", "ied"), ("y", "i"), ("tion", "shun"), ("qu", "kw"),
    ("th", "t"), ("ol", "all"), ("am", "um"), ("ep", "ap"), ("in", "en"),
    ("ar", "er"), ("or", "er"), ("ce", "se"), ("ci", "si"), ("pr", "pra"),
]
OCR_RULES = [
    ("m", "rn"), ("rn", "m"), ("l", "1"), ("i", "l"), ("o", "0"), ("e", "c"), ("c", "e"),
    ("cl", "d"), ("d", "cl"), ("h", "b"), ("n", "ri"), ("u", "ii"), ("t", "f"), ("a", "o"),
    ("s", "5"), ("g", "q"), ("li", "h"), ("in", "m"),
]
VOWELS = set("aeiou")


def _apply_rule(rng: random.Random, word: str, rules) -> str:
    options = [(a, b, i) for a, b in rules for i in range(len(word)) if word.lower().startswith(a, i)]
    if not options:
        return word
    a, b, i = rng.choice(options)
    return word[:i] + b + word[i + len(a):]


def phonetic(rng: random.Random, word: str, edits: int) -> str:
    out = word.lower()
    for _ in range(edits):
        out = _apply_rule(rng, out, PHONETIC_RULES)
    return out


def ocr(rng: random.Random, word: str, edits: int) -> str:
    out = word
    for _ in range(edits):
        out = _apply_rule(rng, out, OCR_RULES)
    return out


def word_split(rng: random.Random, word: str) -> str:
    w = word.lower()
    cuts = [i for i in range(3, len(w) - 2) if w[i - 1] in VOWELS and w[i] not in VOWELS]
    if not cuts:
        return w
    i = rng.choice(cuts)
    return w[:i] + " " + w[i:]


class Generator:
    def __init__(self, lex: Lexicon, seed: int):
        self.lex = lex
        self.rng = random.Random(seed)

    # A garble must not collide with any dictionary surface (it would then be a
    # different, valid term) and must differ from the clean form.
    def _ok_garble(self, g: str, clean: str) -> bool:
        return norm(g) != norm(clean) and not self.lex.exact(g) and len(g.strip()) >= 3

    def garble(self, clean: str, modality: str) -> tuple[str | None, str | None]:
        rng = self.rng
        observed = OBSERVED_ASR.get(clean, [])
        for _ in range(30):
            if modality == "ocr":
                g, kind = ocr(rng, clean, rng.choice([1, 1, 2])), "ocr"
            else:
                r = rng.random()
                if observed and r < 0.25:
                    g, kind = rng.choice(observed), "asr_observed"
                elif r < 0.45 and " " not in clean:
                    g, kind = word_split(rng, clean), "word_split"
                    if rng.random() < 0.4:
                        g, kind = phonetic(rng, g, 1), "word_split+phonetic"
                else:
                    g, kind = phonetic(rng, clean, rng.choice([1, 2, 2, 3])), "phonetic"
            if self._ok_garble(g, clean):
                return g, kind
        return None, None  # no safe garble (e.g. very short word): caller keeps it clean

    # ── item builders: each returns (clean_text, noisy_text, label or None) ──
    def drug_item(self, modality: str) -> tuple[str, str, dict]:
        rng = self.rng
        r = rng.random()
        if r < 0.30:
            name = rng.choice(sorted(DRUGS))
            return name, name, dict(label_type="already_correct", gold=name, accept=[name],
                                    noise="none", category="medication")
        if r < 0.66:
            name = rng.choice(sorted(DRUGS))
            g, kind = self.garble(name, modality)
            if g is None:
                return name, name, dict(label_type="already_correct", gold=name, accept=[name],
                                        noise="none", category="medication")
            return name, g, dict(label_type="correctable", gold=name, accept=DRUGS[name][0],
                                 noise=kind, category="medication")
        if r < 0.72:
            intended, said = rng.choice(LOOKALIKE_PAIRS)
            if rng.random() < 0.5:
                intended, said = said, intended
            return intended, said, dict(label_type="lookalike_substitution", gold=intended,
                                        accept=[], noise="lookalike_substitution", category="medication",
                                        note=f"transcript has the valid drug {said!r}; {intended!r} was meant")
        if r < 0.80:
            blend, a, b = rng.choice(AMBIGUOUS_BLENDS)
            intended = rng.choice([a, b])
            return intended, blend, dict(label_type="ambiguous", gold=intended, accept=[],
                                         noise="lookalike_blend", category="medication",
                                         note=f"blend of {a!r} and {b!r}")
        name = rng.choice(sorted(OOD_DRUGS))
        if rng.random() < 0.5:
            noisy, kind = name, "none"
        else:
            noisy, kind = self.garble(name, modality)
            if noisy is None:
                noisy, kind = name, "none"
        return name, noisy, dict(label_type="out_of_dictionary", gold=name, accept=[],
                                 noise=kind, category="medication",
                                 reviewed_non_targets=OOD_DRUGS[name])

    def dose_parts(self, gold_name: str, modality: str):
        """Returns list of (clean, noisy, label_or_None) segments for ' <amount> <unit>'."""
        rng = self.rng
        doses = DRUGS[gold_name][1] if gold_name in DRUGS else OOD_DOSES
        amount, unit = rng.choice(doses)
        r = rng.random()
        clean = f"{amount} {unit}"
        if r < 0.08 and "." not in amount:
            # 8 vs 80 style: drop a trailing zero if there is one, else add one
            wrong = amount[:-1] if len(amount) > 1 and amount.endswith("0") else amount + "0"
            noisy, kind = f"{wrong} {unit}", "dose_magnitude"
        elif r < 0.13 and unit in ("mg", "mcg"):
            noisy, kind = f"{amount} {'mcg' if unit == 'mg' else 'mg'}", "unit_confusion"
        elif r < 0.18:
            noisy, kind = amount, "missing_unit"
        else:
            return [(" " + clean, " " + clean, None)]
        return [(" " + clean, " " + noisy, dict(label_type="dose_unit", gold=clean, accept=[clean],
                                                noise=kind, category="dose"))]

    def condition_item(self, modality: str) -> tuple[str, str, dict]:
        rng = self.rng
        r = rng.random()
        if r < 0.12:
            name = rng.choice(sorted(OOD_CONDITIONS))
            return name, name, dict(label_type="out_of_dictionary", gold=name, accept=[],
                                    noise="none", category="condition",
                                    reviewed_non_targets=OOD_CONDITIONS[name])
        name = rng.choice(sorted(CONDITIONS))
        if r < 0.55:
            return name, name, dict(label_type="already_correct", gold=name, accept=CONDITIONS[name],
                                    noise="none", category="condition")
        g, kind = self.garble(name, modality)
        if g is None:
            return name, name, dict(label_type="already_correct", gold=name, accept=CONDITIONS[name],
                                    noise="none", category="condition")
        return name, g, dict(label_type="correctable", gold=name, accept=CONDITIONS[name],
                             noise=kind, category="condition")

    def abbreviation_item(self) -> tuple[str, str, dict]:
        rng = self.rng
        if rng.random() < 0.6:
            ab = rng.choice([a for a in sorted(ABBREVIATIONS) if a not in ("BID", "QHS", "PRN")])
            return ab, ab, dict(label_type="abbreviation", gold=ab, accept=ABBREVIATIONS[ab],
                                noise="abbreviation", category="abbreviation")
        ab = rng.choice(DICT_ABBREVIATIONS)
        return ab, ab, dict(label_type="already_correct", gold=ab, accept=[ab],
                            noise="none", category="abbreviation")

    def allergy_item(self, modality: str) -> tuple[str, str, dict]:
        rng = self.rng
        name = rng.choice(sorted(ALLERGENS))
        accept = ALLERGENS[name]
        if accept is None:
            return name, name, dict(label_type="out_of_dictionary", gold=name, accept=[],
                                    noise="none", category="allergy",
                                    reviewed_non_targets=ALLERGEN_NON_TARGETS.get(name, []))
        if rng.random() < 0.5:
            return name, name, dict(label_type="already_correct", gold=name, accept=accept,
                                    noise="none", category="allergy")
        g, kind = self.garble(name, modality)
        if g is None:
            return name, name, dict(label_type="already_correct", gold=name, accept=accept,
                                    noise="none", category="allergy")
        return name, g, dict(label_type="correctable", gold=name, accept=accept, noise=kind, category="allergy")

    # ── case templates ──
    def case(self, idx: int, prefix: str = "gate") -> dict:
        rng = self.rng
        template = rng.choices(["med_history", "dictation", "scanned_list"], weights=[0.4, 0.3, 0.3])[0]
        modality = "ocr" if template == "scanned_list" else "asr"
        segs: list[tuple[str, str, dict | None]] = []

        def lit(text: str):
            segs.append((text, text, None))

        def item(builder_out):
            clean, noisy, label = builder_out
            segs.append((clean, noisy, label))
            return label

        def med_with_dose(freqs):
            lab = item(self.drug_item(modality))
            for s in self.dose_parts(lab["gold"], modality):
                segs.append(s)
            lit(" " + rng.choice(freqs))

        n_meds = rng.choice([2, 3, 3, 4])
        if template == "med_history":
            lit("Doctor: What medications are you taking right now? Patient: I take ")
            for i in range(n_meds):
                if i:
                    lit(", and " if i == n_meds - 1 else ", ")
                med_with_dose(ASR_FREQ)
            lit(". I keep a list in my wallet. Doctor: What are you being treated for? Patient: ")
            item(self.condition_item(modality))
            if rng.random() < 0.6:
                lit(" and ")
                item(self.condition_item(modality))
            lit(". Doctor: Any allergies? Patient: ")
            if rng.random() < 0.7:
                item(self.allergy_item(modality))
                lit(", it gave me a rash.")
            else:
                lit("No known drug allergies.")
            if rng.random() < 0.4:
                lit(" Doctor: Noted, history of ")
                item(self.abbreviation_item())
                lit(".")
        elif template == "dictation":
            lit("Assessment: ")
            item(self.condition_item(modality))
            lit(", stable. ")
            if rng.random() < 0.5:
                lit("Also ")
                item(self.abbreviation_item())
                lit(". ")
            lit("Plan: continue ")
            for i in range(n_meds - 1):
                if i:
                    lit(", ")
                med_with_dose(ASR_FREQ)
            lit(". Start ")
            med_with_dose(ASR_FREQ)
            lit(f". Follow up in {rng.choice(['two', 'four', 'six'])} weeks, relax and plan to recheck labs in April.")
        else:
            lit("MEDICATION LIST\n")
            for i in range(n_meds):
                lit(f"{i + 1}. ")
                med_with_dose(OCR_FREQ)
                lit("\n")
            lit("PROBLEM LIST: ")
            item(self.condition_item(modality))
            lit("; ")
            item(self.abbreviation_item())
            lit("\nALLERGIES: ")
            if rng.random() < 0.7:
                item(self.allergy_item(modality))
            else:
                lit("NKDA")
            lit("\n")

        clean, noisy, items = "", "", []
        for c, n, label in segs:
            if label is not None:
                raw = n.strip()
                start = len(noisy) + (len(n) - len(n.lstrip()))
                items.append(dict(item_id=(f"{idx:04d}" if prefix == "gate" else f"{prefix}{idx:04d}") + f"-{len(items):02d}", raw_span=raw, start=start, **label))
            clean += c
            noisy += n
        return dict(case_id=f"{prefix}_{idx:04d}", template=template, modality=modality,
                    noisy_transcript=noisy, clean_transcript=clean, items=items)


def build() -> tuple[dict, dict, dict]:
    lex = Lexicon(load_records())
    gen = Generator(lex, SEED)
    cases = [gen.case(i) for i in range(N_CASES)]
    order = list(range(N_CASES))
    random.Random(SEED + 1).shuffle(order)
    n_dev = int(N_CASES * DEV_FRACTION)
    dev_ids = set(order[:n_dev])
    dev = [c for i, c in enumerate(cases) if i in dev_ids]
    test = [c for i, c in enumerate(cases) if i not in dev_ids]
    meta = dict(corpus_version=CORPUS_VERSION, seed=SEED, generator="scripts/gate_eval/generate_corpus.py",
                provenance="fully synthetic; no real patient data; no public clinical text used")
    dev_doc = dict(meta, split="dev", cases=dev)
    test_doc = dict(meta, split="test", cases=test,
                    sealed_note="TEST is for the final report only. Do not inspect, tune on, or run it except via scripts/gate_eval/final_test_run.py.")
    return dev_doc, test_doc, meta


def build_confirm() -> dict:
    """The pre-registered confirmation set: same generator, new seed, new ids."""
    gen = Generator(Lexicon(load_records()), CONFIRM_SEED)
    meta = dict(corpus_version=CORPUS_VERSION, seed=CONFIRM_SEED, generator="scripts/gate_eval/generate_corpus.py --confirm",
                provenance="fully synthetic; no real patient data; no public clinical text used",
                plan="docs/CONFIRMATION_PLAN.md")
    return dict(meta, split="confirm", cases=[gen.case(i, prefix="conf") for i in range(N_CONFIRM)],
                sealed_note="Evaluated once with frozen thresholds via final_test_run.py --split confirm.")


def dump(doc: dict) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify committed files match a fresh generation")
    ap.add_argument("--confirm", action="store_true", help="write the confirmation set (confirm.json)")
    args = ap.parse_args()
    if args.confirm and not args.check:
        path = OUT_DIR / "confirm.json"
        if path.exists():
            print("Refusing to overwrite confirm.json.")
            sys.exit(2)
        doc = build_confirm()
        text = dump(doc)
        path.write_text(text, encoding="utf-8")
        manifest = dict({k: v for k, v in doc.items() if k != "cases"}, cases=len(doc["cases"]),
                        items=sum(len(c["items"]) for c in doc["cases"]),
                        sha256={"confirm.json": hashlib.sha256(text.encode("utf-8")).hexdigest()})
        (OUT_DIR / "confirm_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return
    dev, test, meta = build()
    texts = {"dev.json": dump(dev), "test.json": dump(test)}
    if args.check and (OUT_DIR / "confirm.json").exists():
        texts["confirm.json"] = dump(build_confirm())
    if args.check:
        bad = [n for n, t in texts.items() if (OUT_DIR / n).read_text(encoding="utf-8") != t]
        print("MISMATCH: " + ", ".join(bad) if bad else "OK: committed corpus matches generator output")
        sys.exit(1 if bad else 0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "test.json").exists():
        print("Refusing to overwrite an existing split. Delete dev.json/test.json/split_manifest.json deliberately to regenerate.")
        sys.exit(2)
    for n, t in texts.items():
        (OUT_DIR / n).write_text(t, encoding="utf-8")
    manifest = dict(meta, dev_cases=len(dev["cases"]), test_cases=len(test["cases"]),
                    dev_items=sum(len(c["items"]) for c in dev["cases"]),
                    test_items=sum(len(c["items"]) for c in test["cases"]),
                    sha256={n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()})
    (OUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
