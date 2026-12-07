"""Offline backend: deterministic, no network, same contracts as the production pieces."""

from backend.correction.service import correct_transcript
from backend.local.extractor import extract_with_offsets
from backend.local.retriever import retrieve, term_exists_exact


def test_exact_term_scores_one_and_identity_check_finds_it():
    assert retrieve("Atorvastatin", 3, None)[0]["similarity"] == 1.0
    assert term_exists_exact("atorvastatin")["term"] == "Atorvastatin"
    assert term_exists_exact("zzyxomab") is None


def test_ingredient_alias_carries_replacement_text():
    top = retrieve("lisinopril", 3, "Medication")[0]
    assert top["term"] == "Lisinopril and Hydrochlorothiazide"
    assert top["replacement"] == "Lisinopril"


def test_extractor_offsets_are_exact_and_doses_are_skipped():
    text = "Patient: I take atorvastatn 20 mg every morning and Lisinopril 10 mg."
    out = extract_with_offsets(text)
    for cand, s, e in out:
        assert text[s:e] == cand.raw_term
    raws = [c.raw_term.lower() for c, _, _ in out]
    assert "atorvastatn" in raws and "lisinopril" in raws
    assert not any(r in ("20 mg", "mg", "every morning") for r in raws)


def test_full_correction_runs_offline():
    from backend.local.extractor import extract_medical_candidates
    res = correct_transcript(
        "Patient takes atorvastatn 20 mg daily.",
        _extract_fn=extract_medical_candidates, _retrieve_fn=retrieve, _identity_check_fn=term_exists_exact,
    )
    assert res.candidates_extracted >= 1
    assert res.original_transcript.startswith("Patient")
