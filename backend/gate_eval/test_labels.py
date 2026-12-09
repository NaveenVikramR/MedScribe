"""Label integrity for the gate-eval corpus (runs offline against the committed dictionary)."""

import importlib.util
import json
from pathlib import Path

from backend.gate_eval.lexicon import Lexicon, load_records

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "gate_eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


validate = _load_script("validate_labels")
generate = _load_script("generate_corpus")


def test_committed_labels_validate_against_dictionary():
    errors, stats = validate.validate_all()
    assert errors == []
    assert stats["dev"]["cases"] + stats["test"]["cases"] >= 200


def test_corpus_is_reproducible_from_generator():
    dev, test, _ = generate.build()
    assert generate.dump(dev) == (ROOT / "eval_data/gate_eval/dev.json").read_text(encoding="utf-8")
    assert generate.dump(test) == (ROOT / "eval_data/gate_eval/test.json").read_text(encoding="utf-8")


def _case(items, noisy, clean):
    return {"case_id": "t", "noisy_transcript": noisy, "clean_transcript": clean, "items": items}


def test_validator_rejects_stale_and_wrong_labels():
    lex = Lexicon(load_records())
    # accepted output that is not in the dictionary (stale term)
    bad = _case([{"item_id": "a", "raw_span": "atorvastatn", "start": 6, "label_type": "correctable",
                  "gold": "Atorvastatin", "accept": ["Atorvastatin Calcium Extra"]}],
                "takes atorvastatn", "takes Atorvastatin")
    assert any("not a dictionary surface" in e for e in validate.validate_case(lex, bad))
    # out-of-dictionary label for a term that IS in the dictionary
    bad2 = _case([{"item_id": "b", "raw_span": "Warfarin", "start": 0, "label_type": "out_of_dictionary",
                   "gold": "Warfarin", "accept": [], "reviewed_non_targets": []}], "Warfarin", "Warfarin")
    assert any("IS in the dictionary" in e for e in validate.validate_case(lex, bad2))
    # offset mismatch
    bad3 = _case([{"item_id": "c", "raw_span": "Warfarin", "start": 3, "label_type": "already_correct",
                   "gold": "Warfarin", "accept": ["Warfarin"]}], "Warfarin", "Warfarin")
    assert any("offset" in e for e in validate.validate_case(lex, bad3))


def test_manifest_records_split_sizes():
    m = json.loads((ROOT / "eval_data/gate_eval/split_manifest.json").read_text())
    assert m["dev_cases"] == 120 and m["test_cases"] == 120


def test_validator_rejects_out_of_dictionary_gold_with_dictionary_singular():
    lex = Lexicon(load_records())
    assert lex.exact("Seizure")
    item = {"item_id": "t:0", "raw_span": "seizures", "gold": "seizures", "start": 4, "label_type": "out_of_dictionary",
            "accept": [], "reviewed_non_targets": sorted(validate.containing_terms(lex, "seizures"))}
    errs = validate.validate_case(lex, _case([item], "had seizures.", "had seizures."))
    assert any("singular/plural" in e for e in errs)


def test_errata_match_only_the_listed_items():
    errata = validate.load_errata()
    hit = {"label_type": "out_of_dictionary", "gold": "seizures"}
    assert validate.erratum_for(hit, errata)["correction"]["label_type"] == "correctable"
    assert validate.erratum_for({"label_type": "out_of_dictionary", "gold": "seizure"}, errata) is None
    assert validate.erratum_for({"label_type": "correctable", "gold": "seizures"}, errata) is None


def test_every_percentage_in_results_doc_is_generated():
    check = _load_script("check_results_numbers")
    assert check.unknown_in(ROOT / "docs" / "RESULTS.md") == []


def test_confirmation_set_is_reproducible_and_disjoint():
    p = ROOT / "eval_data/gate_eval/confirm.json"
    if not p.exists():
        return
    assert generate.dump(generate.build_confirm()) == p.read_text(encoding="utf-8")
    errors, stats = validate.validate_all()
    assert errors == [] and stats["confirm"]["cases"] == 1000
    assert stats["confirm"]["transcripts_identical_to_dev_or_test"] == 0


def test_manual_aliases_resolve_and_are_off_for_evaluation():
    from backend.gate_eval.lexicon import Lexicon, get_lexicon, load_manual_aliases, load_records
    manual = load_manual_aliases()
    assert len(manual) == 6
    lex = Lexicon(load_records(), manual)          # raises if a target id is unknown
    assert lex.exact_ids("Prozac") == {"MED00368"}
    assert not get_lexicon().exact("Prozac")        # evaluation lexicon: as published, without them
