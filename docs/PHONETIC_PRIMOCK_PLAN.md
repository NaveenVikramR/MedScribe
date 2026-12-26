# Plan: phonetic baseline and a real-speech set (PriMock57)

Written before the phonetic baseline's DEV selection and before any PriMock57
audio is transcribed or scored. Everything below is fixed here. Changes after
this commit are amendments, dated and listed at the end.

## Part A: phonetic baseline

**Why:** related work retrieves candidate terms by sound (for example a
knowledge graph plus phonetic features). Reviewers will ask how a plain
phonetic matcher compares with the raw-span gate.

**What:** `backend/gate_eval/baselines.PhoneticCorrector`.
* Every dictionary surface (canonical name, salt-stripped name, alias,
  ingredient; manual aliases excluded, as everywhere) is keyed by its Double
  Metaphone code (Philips 2000; `metaphone` 0.6). Each word's primary code, and
  its alternate code where one exists, is concatenated without spaces, so an
  ASR word split ("omepra zole") keys like the whole word.
* The raw span is keyed the same way. The proposal is the surface with the
  highest normalised Levenshtein similarity between keys.
* Margin: the similarity over the nearest surface that writes different
  text. When two surfaces share the best key but write different text, the
  margin is 0.
* Output rule: the same as the edit-distance baseline (canonical term, or the
  ingredient itself for a combination-ingredient alias).
* Decision: auto-correct if similarity ≥ t and margin ≥ m. Otherwise leave the
  span alone, or send it to review when similarity ≥ t but the margin is too
  small, exactly as the edit-distance baseline does.

**Selection:**
* (t, m) are chosen on DEV only (production signals), with the pre-registered
  rule, the edit-distance grids and Amendment 1 of `RAW_SPAN_GATE_PLAN.md`
  (`scripts/gate_eval/sweep_phonetic.py`).
* They are frozen in `results/dev_selection_production_phonetic.json`.

**Disclosure:**
* Before this plan was written, the corrector was tried by hand on 14
  example spans, some of them from TEST and the real-noise set. No result on
  any split was computed.
* The design was not changed after that check. It makes poor proposals on
  some of those examples, for instance `quetapine` → "Gut Pain".

**Evaluation:**
* TEST and the real-noise set were run before this baseline existed.
  Evaluating it there is **post-hoc**: it re-scores cached signals with the
  frozen (t, m) and is logged under `post_hoc_analyses`. This uses
  `scripts/gate_eval/phonetic_baseline.py`, which also runs the paired tests
  of `paired_tests.py` against raw_span_full.
* On PriMock57 (Part B) it is a frozen variant of the pre-registered run.

## Part B: real recorded consultations (PriMock57)

**Data:** PriMock57 (Papadopoulos Korfiatis et al., ACL 2022;
github.com/babylonhealth/primock57, CC BY 4.0).
* 57 mock primary-care consultations. Clinicians consult and staff act as
  patients from case cards.
* Doctor and patient are recorded on separate channels (16 kHz WAV), with
  manual utterance-level transcripts (Praat TextGrid).
* This is real, spontaneous, role-played speech: not TTS and not a template.
* The audio is not redistributed here. The build script downloads it, and
  the ASR outputs are committed.

**Clean reference:** each TextGrid utterance with annotation tags removed.
* `<UNSURE>x</UNSURE>` becomes `x`.
* `<UNIN/>` and `<INAUDIBLE_SPEECH/>` are removed.
* Utterances left empty are dropped.

**Items (what is labelled):**
* Every case-insensitive, whole-word match in a clean utterance of a
  dictionary surface of at least 4 characters. Longest match first,
  non-overlapping.
* The category comes from the dictionary.
* Only dictionary terms are labelled. Medical terms outside the dictionary
  (e.g. paracetamol, if absent) are not items. As on every other split, an
  auto-correction that writes over unlabelled text counts as wrong.
* Generic dictionary entries such as "pain" or "cold" are included as they
  come. They are what the system meets in real speech. Results are also
  reported for medications separately.

**ASR:**
* faster-whisper `small.en`, beam 5, temperature 0, CPU int8, no VAD. The
  settings are the same as `real_noise.py`.
* It runs on every item-bearing utterance, cut from its own channel at the
  TextGrid boundaries, padded by 0.25 s on each side. 1041 utterances, 2.1 h
  of speech.
* Utterances without items are not transcribed or scored.

**Labels:** each clean item is aligned to the Whisper output with
`real_noise.align_span` and labelled with `real_noise.label_term`.
* `already_correct`: Whisper wrote the term.
* `correctable`: Whisper garbled a dictionary term.
* `lookalike_substitution`: Whisper wrote a different valid dictionary term.
* Items that Whisper dropped are excluded and counted.
* Nobody chooses the labels; the rule is mechanical.

**Cases:**
* For each consultation, the item-bearing utterances of both speakers are put
  in time order, each prefixed with "Doctor:" or "Patient:".
* They are grouped greedily into cases of at most 1200 characters of ASR
  text, made of whole utterances. That is a similar size to the corpus cases.
* Case ids are `primock_<consultation>_<k>`.
* The noisy transcript is the Whisper text; the clean transcript is the
  manual text.
* Built by `scripts/gate_eval/primock.py` into `eval_data/gate_eval/primock.json`.

**Run:**
* Once per backend with `final_test_run.py --split primock`, ledgered like
  TEST.
* Every configuration is frozen as already selected on DEV: legacy, chosen,
  raw_span_full, raw_span_only, confidence_only, edit_distance, llm_direct,
  and phonetic (Part A). On the offline backend, its chosen thresholds.
* Extractor: `openai/gpt-oss-120b`, as for TEST.

**Reported:**
* Per variant: auto-corrections, wrong auto-corrections, the wrong-AC share
  with its exact 95% interval, wrong auto-corrections per gated decision,
  review rate, recall on correctable items, and correctable items left
  silent.
* Each figure for all items and for medications only.

**Paired tests:**
* Primary: raw_span_full vs chosen.
* Secondary, Holm-adjusted: vs legacy, llm_direct, edit_distance and
  phonetic.
* Exact McNemar and a case-level paired bootstrap, as in `paired_tests.py`.

**Expectations stated in advance:**
* Whisper `small.en` transcribes most dictionary terms in clear speech
  correctly, so correctable items will be few. Recall estimates will be
  imprecise.
* This set mainly measures harm: how often each system rewrites what was
  correctly said.
* No target is set for it. The 3% criterion belongs to TEST.

## Amendments

(none)
