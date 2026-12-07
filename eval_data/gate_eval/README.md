# Gate-evaluation corpus

Fully synthetic. No real patient data, and no public clinical text
(MTSamples or otherwise) is used. Built by
`scripts/gate_eval/generate_corpus.py` (seed `20261207`) and split **once**
into DEV (tuning) and TEST (sealed, final report only). SHA-256 hashes of both
files are in `split_manifest.json`, and `validate_labels.py` fails if either
file changes after the split.

| | cases | labeled items |
|---|---|---|
| DEV | 120 | 668 |
| TEST | 120 | 704 |

Sources of names: the committed dictionary (`etl/output/medical_knowledge.json`,
derived from the NLM drug portal list), plus real drug and condition names
that are deliberately absent from it (out-of-dictionary controls). Some
misspellings are real Whisper outputs observed in this repo's legacy run;
the rest come from seeded phonetic, word-split and OCR noise.

Each item records `raw_span`, its character offset `start`, `gold`,
`label_type`, and `accept`: the dictionary strings that count as a correct
auto-correction. A salt form of the same drug counts; a combination product
never does.

| label_type | meaning | what counts as a wrong auto-correction |
|---|---|---|
| `correctable` | garbled; a dictionary target exists | any output not in `accept` |
| `already_correct` | exact dictionary term | any change |
| `out_of_dictionary` | real term, not in the dictionary | any change (near-miss entries reviewed in `reviewed_non_targets`) |
| `lookalike_substitution` | a valid but wrong drug was transcribed | any change except to the intended drug |
| `ambiguous` | garble sits between two drugs | any change |
| `abbreviation` | abbreviation not in the dictionary | change to anything outside `accept`; leaving it is fine |
| `dose_unit` | 8 vs 80, mg vs mcg, missing unit | the term gate does not handle doses; reported separately |

Check: `python scripts/gate_eval/validate_labels.py` and
`python scripts/gate_eval/generate_corpus.py --check`.

Known simplifications: dosing frequencies are drawn at random (some are not
clinically typical), and out-of-dictionary drugs get generic doses.
