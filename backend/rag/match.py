"""Result type shared by the database retriever and the offline retriever (no heavy imports)."""


class MedicalMatch(dict):
    """
    Typed dict shape:
        id          : str   — original record ID (e.g. "MED00001")
        term        : str   — medical term
        category    : str   — "Medication" | "Disease" | "Treatment"
        similarity  : float — cosine similarity in [0, 1]; higher = more similar
        matched_via : str   — "canonical_name" | "alias" (which representation
                      produced this match's similarity score)
        replacement : str   — optional; text to write when it differs from
                      `term` (set for ingredient-alias matches)
    """
