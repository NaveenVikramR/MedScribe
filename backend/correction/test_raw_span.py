"""Raw-span check: string-only evidence that the transcript supports an edit."""

from backend.correction.raw_span import (
    RivalIndex, abbreviation_supported, edit_sim, raw_sim, raw_span_passes, raw_span_signal, schwartz_hearst,
)


def test_edit_sim_ignores_spaces_case_and_punctuation():
    assert edit_sim("metfor min", "Metformin") == 1.0
    assert edit_sim("Lisinopril.", "lisinopril") == 1.0
    assert edit_sim("", "x") == 0.0


def test_raw_sim_also_compares_without_salt_suffix():
    assert raw_sim("tramadol", "Tramadol Hcl") == 1.0
    assert raw_sim("tramadol", "Tramadol Hcl") > edit_sim("tramadol", "Tramadol Hcl")


def test_schwartz_hearst_short_forms():
    assert schwartz_hearst("HTN", "Hypertension")
    assert schwartz_hearst("COPD", "Chronic Obstructive Pulmonary Disease")
    assert not schwartz_hearst("CKD", "Kidney Disease")       # first letter must start a word
    assert not schwartz_hearst("NKDA", "Drug Allergies")


def test_abbreviation_path_requires_an_expansion():
    assert abbreviation_supported("AFib", "Atrial Fibrillation")
    assert not abbreviation_supported("PO", "POF")              # not twice as long
    assert not abbreviation_supported("lisinopril", "Lisinopril")  # not a short form


def test_rival_margin_flags_blends():
    idx = RivalIndex([("Glipizide", "Glipizide"), ("Glyburide", "Glyburide"), ("Lisinopril", "Lisinopril")])
    blend = raw_span_signal("glypizide", "Glipizide", idx)
    clean = raw_span_signal("lisenopril", "Lisinopril", idx)
    assert blend.rival_text == "Glyburide"
    assert clean.raw_margin > blend.raw_margin


def test_rival_ignores_surfaces_that_write_the_same_text():
    idx = RivalIndex([("Tramadol Hcl", "Tramadol Hcl"), ("Tramadol", "Tramadol Hcl"), ("Trandolapril", "Trandolapril")])
    s = raw_span_signal("trumadol", "Tramadol Hcl", idx)
    assert s.rival_text == "Trandolapril"


def test_passes_thresholds_and_off_switch():
    idx = RivalIndex([("Glipizide", "Glipizide"), ("Glyburide", "Glyburide")])
    s = raw_span_signal("glypizide", "Glipizide", idx)
    assert raw_span_passes(s, -1.0, -1.0)
    assert not raw_span_passes(s, 0.5, 0.5)
    assert raw_span_passes(s, 0.5, -1.0)
