# Pre-registration: raw-span gate and baselines (written before the production TEST run is resumed)

**Why**

On the production stack the similarity gate scores the LLM's *guess*
(`normalized_term`) against the dictionary, never the transcript
(`docs/AUDIT.md`, G2). If the LLM confidently names a real drug, all three
gates pass. On DEV no threshold setting met the 3% target; the fallback point
made 11 wrong out of 141 auto-corrections (`docs/RESULTS.md` §9). The
raw-span gate adds a check the LLM cannot vouch for: does the text actually in
the transcript support the edit, judged on characters alone?

Reviewers will also ask what the gate buys over simpler systems, so three
baselines are fixed here too. All of them are tuned on DEV and evaluated on
TEST in the same single run.

**State of TEST when this was written**

* The production TEST run stopped after 58 of 120 cases (Groq quota). Those
  extractions are in `eval_data/gate_eval/signals/partial/test_production.json`
  (sha256 `bd868b9b…10ea85`, committed in 97f6edb). No TEST metric has been
  computed from them, and no production run is in `results/test_ledger.json`.
* While designing the raw-span gate, only the checkpoint's metadata was read
  (case count, split hash, model name). No TEST candidate, match or label was
  inspected.
* The retrieval stack was rebuilt in a fresh container from git (6996 records,
  335 aliases). Re-running retrieval on all 405 cached DEV decisions gave
  identical top-3 ids and similarities, and identical identity-protection
  results. So the remaining 62 TEST cases go through the same retriever as the
  first 58.

**What was done on DEV before this was written (disclosed)**

The raw-span measure was designed by looking at DEV production decisions:
* raw-vs-written character similarity alone missed the ambiguous blends
  (`glypizide`, `trazodol`), which led to the rival margin;
* abbreviations score about 0.2 on characters, which led to the
  Schwartz–Hearst path;
* salt suffixes (`Tramadol Hcl`) led to comparing the salt-stripped form too.

No thresholds had been selected when this was written. They are chosen by
`scripts/gate_eval/sweep_raw_span.py`, run after this file is committed. Its
output is committed before the TEST run is resumed.

## Fixed now

| | |
|---|---|
| Measure | `backend/correction/raw_span.py` as committed with this file. `raw_sim` = normalised Levenshtein similarity over `[a-z0-9]` between the raw span and the written text (or its salt-stripped form; higher kept). `raw_margin` = `raw_sim` minus the best similarity between the raw span and any dictionary surface that writes different text. A short form (2–6 letters/digits, ≥ 2 capitals) passes instead if it is a Schwartz & Hearst (2003) match of a written text at least twice as long. |
| Gate semantics | Checked only for a candidate the existing gates would auto-correct. If it fails, the candidate goes to **review** (`review_required`), never silently ignored. Off by default (`CorrectionConfig.raw_span_min_sim/min_margin = -1`), so all earlier results are unchanged. Tested in `backend/gate_eval/test_scoring.py`: engine and vectorised replay agree. |
| Backend | Production: Groq `openai/gpt-oss-120b` extraction (temperature 0.1), MiniLM + pgvector retrieval. Same model as the 58 checkpointed cases. |
| Selection rule | Unchanged from `docs/AUDIT.md` §6 (`backend/gate_eval/selection.py`): maximise DEV auto-correct rate subject to the bootstrap upper 95% bound of wrong-AC share ≤ 3%. Ties go to stricter thresholds (similarity, confidence, margin, then raw_sim, raw_margin). If nothing qualifies, take the lowest upper bound. Bootstrap: 2000 case resamples, seed 0. |
| Grids | similarity 0.40–1.00 step 0.01; confidence 0.00–0.95 step 0.05; margin {0, .01, .02, .03, .05, .075, .10, .15, .20, .30} (all as in the original sweep). raw_sim {off, 0.50–0.90 step 0.05}; raw_margin {off, 0.00–0.30 step 0.05}. |

**Variants evaluated on TEST**

| name | what | tuned on DEV |
|---|---|---|
| **raw_span_full** (primary) | existing three gates + raw-span gate | all five thresholds jointly |
| chosen (already fixed) | existing gates at 0.92 / 0.85 / 0.00, no raw-span gate | already selected (`dev_selection_production.json`, sha256 `cde613fc…6c2d`) |
| raw_span_only | raw-span gate alone (similarity 0, confidence and margin off) | raw_sim × raw_margin |
| confidence_only | top retrieved match written when the LLM's self-reported confidence ≥ t | t ∈ 0.00–1.00 step 0.01 |
| edit_distance | spelling corrector over the same dictionary: nearest surface by normalised Levenshtein, if similarity ≥ s and margin over the nearest different output ≥ m (ambiguous → review). No LLM, no embeddings. | s ∈ 0.50–1.00 step 0.01, m ∈ 0.00–0.30 step 0.05 |
| llm_direct | the LLM's own `normalized_term` written whenever it differs from the raw span. No retrieval, no gate. | nothing to tune |

All variants are scored on the same gated decisions (extracted candidates
that are not identity-protected) with the same correctness definition
(`backend/gate_eval/scoring.py`). For llm_direct, the candidates that identity
protection would have left alone but the LLM would still rewrite are counted
separately. The offline backend's TEST result (`docs/RESULTS.md` §4) is
the extra comparison point. It is already published and is not re-run.

**Outcomes**

* *Primary:* for raw_span_full on production TEST, the number of wrong
  auto-corrections and the exact (Clopper–Pearson) 95% interval of the
  wrong-AC share. It is reported whether or not the upper bound is ≤ 3%.
* *Primary comparison:* raw_span_full against `chosen` on the same TEST
  decisions: wrong auto-corrections, auto-correct rate, review rate, recall.
* *Secondary:* the same figures for every other variant, with case-level
  bootstrap intervals; per-label-type outcomes and every wrong
  auto-correction for raw_span_full.

**Runs**

* Exactly one: `python scripts/gate_eval/final_test_run.py --backend production`.
  It resumes from the checkpoint (the 58 cases are not sent to Groq again),
  then computes every variant above in the same process.
* The ledger entry records the sha256 of `dev_selection_production.json` and
  `dev_selection_production_rawspan.json`.
* A second run is refused without `--force-rerun "<reason>"`.
* If the quota stops the run again, finished cases are checkpointed and
  nothing is computed until all 120 are done.

**Amendment 1 (before TEST; made after the first DEV selection run)**

On the first run of `sweep_raw_span.py` (commit bb3b974), confidence_only
selected threshold 1.00, which makes **no** auto-corrections. No threshold
below 1.00 had an upper bound ≤ 3%. A configuration with zero auto-corrections
has a wrong-AC share of 0, so it trivially satisfies the rule. A baseline that
never corrects says nothing on TEST. So configurations with zero DEV
auto-corrections are now excluded before the rule is applied, for every
variant in this script.
* The other variants' selections were unaffected: their winners all had more
  than 0 auto-corrections.
* The original selection rule in `selection.py` is unchanged. None of the
  earlier selections had 0 auto-corrections.
* TEST had not been touched when this amendment was made.

**Afterwards**

* Nothing is re-tuned on TEST.
* The `seizures` erratum (`label_errata.json`) is handled as before: primary
  results on frozen labels, plus a post-hoc relabelled sensitivity.
* Whatever the outcome, it goes into `docs/RESULTS.md`, including if the
  raw-span gate does worse than `chosen`, or a baseline does as well as the
  gate.

**What this can and cannot show:** this is still one synthetic,
template-generated distribution, labelled by the same author who wrote the
noise models, with 62 + 58 = 120 cases and one extraction run. It is a
held-out test of the selected thresholds, not of real clinical speech.
Run-to-run variance of the extractor (temperature 0.1) is measured
separately.

## Frozen selection (committed before the TEST run is resumed)

`results/dev_selection_production_rawspan.json` (sha256 `a2bb2d14…8e96ad`),
generated by `sweep_raw_span.py` after Amendment 1. In-sample DEV figures:

| variant | sim / conf / margin / raw_sim / raw_margin | rule satisfied | DEV auto-corrected / wrong |
|---|---|---|---|
| raw_span_full (primary) | 1.00 / 0.75 / 0.03 / 0.90 / 0.05 | yes | 105 / 0 |
| raw_span_only | off / off / off / 0.90 / 0.20 | no (fallback) | 100 / 2 |
| confidence_only | off / 0.71 / off | no (fallback) | 318 / 137 |
| edit_distance | 0.92 / margin 0.05 | yes | 53 / 0 |
| llm_direct | n/a | n/a | 310 / 100 |

For comparison, `chosen` (0.92 / 0.85 / 0.00) made 141 / 11 on DEV.

* raw_span_full satisfies the rule only because its bootstrap bound is 0
  (zero DEV errors). Its exact bound is 3.5%.
* Like the original offline selection, the rule reduces to "the most
  permissive zero-error configuration". It is therefore likely to be
  optimistic on DEV, and TEST is what measures that.
* similarity 1.00 means the retrieved match must be an exact embedding hit.
  In practice that requires the LLM's normalized term to be a dictionary
  surface.

## Addendum: real-system noise set (written before it is evaluated)

**Why:** in the main corpus, one person wrote both the noise models and the
labels. This set takes its errors from real engines instead.

**Data:** `eval_data/gate_eval/realnoise.json`, built by
`scripts/gate_eval/real_noise.py`.
* 100 new generator cases (seed 20261209). Only their clean transcripts are
  used.
* 82 spoken cases: espeak-ng TTS → faster-whisper small.en.
* 18 scanned lists: rendered and degraded page → Tesseract 5.
* Labels come from automatically aligning each engine's output to the clean
  script. Doses are excluded.
* 525 items: 152 correctable (150 ASR, 2 OCR), 256 already correct, 91 out
  of dictionary, 26 abbreviations.
* Raw engine outputs are committed in `realnoise_outputs.json`.

**Known weaknesses, stated before scoring:**
* Tesseract made almost no errors on these renderings, so this set is
  effectively an ASR set.
* Automatic alignment sometimes widens a span onto a neighbouring dose
  (`clonase PAM1MG`), or maps a term onto unrelated words. This can only
  make a correct auto-correction harder to score (exact span required), not
  easier.
* The labels have not been checked by hand.

**Evaluation:** once per backend, with every configuration frozen. Nothing is
tuned on this set.
* `final_test_run.py --backend local --split realnoise`: legacy and offline
  chosen.
* `final_test_run.py --backend production --split realnoise`: chosen,
  raw_span_full, the baselines and the ablations.
* Both runs are ledgered. The same outcomes are reported as on TEST.
