"""
Unit tests for backend.rag.aliasing — pure string logic, no DB required.

Run:
    python -m pytest backend/rag/test_aliasing.py -v
"""

from backend.rag.aliasing import (
    generate_aliases,
    normalize_whitespace_hyphenation,
    split_combination_ingredients,
    strip_salt_form,
)


class TestStripSaltForm:
    def test_strips_hcl(self):
        assert strip_salt_form("Atomoxetine HCl") == "Atomoxetine"

    def test_strips_hydrochloride(self):
        assert strip_salt_form("Amantadine Hydrochloride") == "Amantadine"

    def test_strips_besylate(self):
        assert strip_salt_form("Amlodipine Besylate") == "Amlodipine"

    def test_strips_propionate(self):
        assert strip_salt_form("Fluticasone Propionate") == "Fluticasone"

    def test_strips_acetonide(self):
        assert strip_salt_form("Triamcinolone Acetonide") == "Triamcinolone"

    def test_strips_furoate(self):
        assert strip_salt_form("Mometasone Furoate") == "Mometasone"

    def test_strips_dipropionate(self):
        assert strip_salt_form("Beclomethasone Dipropionate") == "Beclomethasone"

    def test_no_suffix_returns_none(self):
        assert strip_salt_form("Metformin") is None

    def test_returns_none_if_unchanged(self):
        assert strip_salt_form("Sodium") is None


class TestNormalizeWhitespaceHyphenation:
    def test_collapses_double_space(self):
        result = normalize_whitespace_hyphenation("Temporomandibular Joint  Syndrome")
        assert result == "Temporomandibular Joint Syndrome"

    def test_normalizes_hyphens(self):
        result = normalize_whitespace_hyphenation("Charcot-Marie-Tooth-Disease")
        assert result == "Charcot Marie Tooth Disease"

    def test_returns_none_if_unchanged(self):
        assert normalize_whitespace_hyphenation("Metformin") is None


class TestSplitCombinationIngredients:
    def test_splits_on_and(self):
        result = split_combination_ingredients("Lisinopril and Hydrochlorothiazide")
        assert result == ["Lisinopril", "Hydrochlorothiazide"]

    def test_splits_on_slash(self):
        result = split_combination_ingredients("NovoLog Mix 70/30")
        assert "NovoLog Mix 70" in result

    def test_no_combo_returns_empty(self):
        assert split_combination_ingredients("Metformin") == []

    def test_short_fragments_dropped(self):
        result = split_combination_ingredients("A and Hydrochlorothiazide")
        assert "A" not in result
        assert "Hydrochlorothiazide" in result


class TestGenerateAliases:
    def test_salt_form_medication(self):
        aliases = generate_aliases("Metformin Hcl", "Medication")
        assert ("Metformin", "normalized") in aliases

    def test_salt_form_not_applied_to_disease(self):
        # "Low Sodium Levels in the Blood" must NOT have "sodium" stripped —
        # this is the exact false-positive scenario from the dictionary audit.
        aliases = generate_aliases("Low Sodium Levels in the Blood", "Disease")
        assert all(a[1] != "normalized" or "sodium" in a[0].lower() for a in aliases)
        # specifically, no alias should have stripped "Sodium" out
        for alias_term, _ in aliases:
            assert "sodium" in alias_term.lower() or alias_term == "Low Sodium Levels in the Blood"

    def test_whitespace_normalization_applies_to_disease(self):
        aliases = generate_aliases("Charcot-Marie-Tooth-Disease", "Disease")
        assert ("Charcot Marie Tooth Disease", "normalized") in aliases

    def test_combination_ingredients_medication(self):
        aliases = generate_aliases("Lisinopril and Hydrochlorothiazide", "Medication")
        types = {a[0]: a[1] for a in aliases}
        assert types.get("Lisinopril") == "ingredient"
        assert types.get("Hydrochlorothiazide") == "ingredient"

    def test_combination_not_split_for_disease(self):
        # "Heartburn and Pregnancy" is a topic title, not a drug combo —
        # must not be split into ingredient aliases.
        aliases = generate_aliases("Heartburn and Pregnancy", "Disease")
        assert all(a[1] != "ingredient" for a in aliases)

    def test_no_self_referential_alias(self):
        aliases = generate_aliases("Metformin", "Medication")
        assert all(a[0].lower() != "metformin" for a in aliases)

    def test_no_duplicate_aliases(self):
        aliases = generate_aliases("Oxycodone HCl", "Medication")
        keys = [a[0].lower() for a in aliases]
        assert len(keys) == len(set(keys))

    def test_clean_term_generates_no_aliases(self):
        assert generate_aliases("Metformin", "Medication") == []

    def test_salt_plus_ingredient_combo(self):
        aliases = generate_aliases(
            "Hydrocodone Bitartrate and Acetaminophen", "Medication"
        )
        types = {a[0]: a[1] for a in aliases}
        assert "Hydrocodone Bitartrate" in types
        assert types["Hydrocodone Bitartrate"] == "ingredient"
        assert "Acetaminophen" in types
