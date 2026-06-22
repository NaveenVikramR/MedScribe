"""
Pure logic for generating alternate lookup forms (aliases) for medical terms.

Three alias-generation strategies, composed by generate_aliases():
  - strip_salt_form()                 : salt-suffix removal (Medication only)
  - normalize_whitespace_hyphenation(): whitespace/hyphen cleanup (all categories)
  - split_combination_ingredients()   : ingredient extraction (Medication only)

No I/O, no database — fully unit-testable.
"""

import re

# Curated, scoped to the suffixes confirmed present in the dictionary analysis.
# Deliberately NOT a blanket list — "sodium"/"calcium"/"potassium" also appear
# in non-drug Disease-category lab/electrolyte terms, so this is only ever
# applied when category == "medication".
#
# "propionate"/"acetonide"/"furoate"/"dipropionate" added after the 25-case
# corpus benchmark confirmed a real gap: "Fluticasone Propionate" had no bare
# "Fluticasone" alias (sim capped at 0.83, below auto-correct threshold) —
# the original 6-suffix list predates inhaled/topical corticosteroid coverage.
SALT_SUFFIXES = [
    "hcl", "hydrochloride", "besylate", "sodium", "potassium", "calcium",
    "propionate", "acetonide", "furoate", "dipropionate",
]

_SALT_PATTERN = re.compile(
    r"\s*\b(" + "|".join(SALT_SUFFIXES) + r")\b\s*", re.IGNORECASE
)

_COMBO_SPLIT_PATTERN = re.compile(r"\s+and\s+|/|\+|\s+with\s+", re.IGNORECASE)
_MIN_INGREDIENT_LEN = 3


def strip_salt_form(term: str) -> str | None:
    """Return the salt-stripped base form, or None if no suffix found / no change."""
    stripped = _SALT_PATTERN.sub(" ", term).strip()
    stripped = re.sub(r"\s+", " ", stripped)
    if stripped and stripped.lower() != term.lower():
        return stripped
    return None


def normalize_whitespace_hyphenation(term: str) -> str | None:
    """Collapse double spaces and normalize hyphens to spaces. None if unchanged."""
    normalized = term.replace("-", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized and normalized.lower() != term.lower():
        return normalized
    return None


def split_combination_ingredients(term: str) -> list[str]:
    """Split a combination-drug term into individual ingredient substrings."""
    parts = _COMBO_SPLIT_PATTERN.split(term)
    if len(parts) < 2:
        return []
    return [p.strip() for p in parts if len(p.strip()) >= _MIN_INGREDIENT_LEN]


def generate_aliases(term: str, category: str) -> list[tuple[str, str]]:
    """
    Generate (alias_term, alias_type) pairs for a medical_terms record.

    alias_type is "normalized" (salt-stripped and/or whitespace-cleaned form
    of the term itself) or "ingredient" (a single ingredient extracted from
    a combination-drug term). Salt-stripping and ingredient-splitting are
    scoped to category == "medication"; whitespace/hyphenation normalization
    applies to all categories.
    """
    aliases: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(alias_term: str, alias_type: str) -> None:
        key = alias_term.lower()
        if key and key not in seen and key != term.lower():
            seen.add(key)
            aliases.append((alias_term, alias_type))

    is_medication = category.lower() == "medication"

    base = None
    if is_medication:
        base = strip_salt_form(term)
        if base:
            _add(base, "normalized")

    ws_normalized = normalize_whitespace_hyphenation(term)
    if ws_normalized:
        _add(ws_normalized, "normalized")
    if base:
        ws_of_base = normalize_whitespace_hyphenation(base)
        if ws_of_base:
            _add(ws_of_base, "normalized")

    if is_medication:
        for ingredient in split_combination_ingredients(term):
            _add(ingredient, "ingredient")
            ingredient_base = strip_salt_form(ingredient)
            if ingredient_base:
                _add(ingredient_base, "ingredient")

    return aliases
