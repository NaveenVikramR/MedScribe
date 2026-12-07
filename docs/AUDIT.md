# Audit: evaluation, gate and labels (December 2026)

This audit was written before any code was changed. Every count below is
produced by `python scripts/gate_eval/audit_legacy.py`, which reads only
committed JSON (no network, no database, no model calls) and writes
`eval_data/gate_eval/audit_legacy.json`. The one manual input is
`eval_data/gate_eval/legacy_edit_judgments.json`: my judgment of each edit
the legacy run made to a transcript, compared with the TTS script. It is
written to be reviewed, and the script refuses to count an edit that has no
judgment.

I could not retrieve the dev.to article "Confidence-Gated AI: When Should a
Model Refuse to Auto-Correct?" from this environment. The design under audit
is the one in the code: auto-correct only if similarity ≥ 0.90, confidence
≥ 0.70 and margin ≥ 0.05 (`backend/correction/models.py`,
`backend/correction/engine.py`). This matches the summary in the task brief.

## 1. The headline number (68 of 83) does not measure the gate

`scripts/analysis/analyze_corpus_pipeline_results.py` over
`eval_data/corpus_pipeline_results.json` reports 68/83 items "fully
successful end to end". Problems with that number:

| # | Finding | Evidence |
|---|---|---|
| E1 | **1 of the 25 cases errored and is silently left out.** The 83 items come from 24 cases. | `hypertension_followup_hard_002` has no `item_results`. |
| E2 | **It is an end-to-end SOAP-inclusion metric, not a correction metric.** An item counts as "corrected" if the name shows up in the corrected transcript *or in the downstream LLM structurer's output* (`attribute_item` in `scripts/analysis/run_corpus_pipeline_analysis.py`). The structurer can repair a name the gate never touched. | 6 of the 68 successful items have a name that does not appear in the corrected transcript at all. |
| E3 | **Matching is bidirectional substring.** An item is still a success if a wrong correction contains the right name, e.g. `Lisinopril` inside `Lisinopril and Hydrochlorothiazide`. | `fuzzy_match` in the same file. |
| E4 | **It cannot see wrong auto-corrections.** It only asks "is the expected name present?", never "did the system write something that wasn't said?". | Of the **46 distinct edits** the legacy run made to transcripts, **7 changed clinical content** (6 inserted a combination product: `Lisinopril and Hydrochlorothiazide` ×5 and `Sitagliptin Metformin HCL` ×1; and `Motherhead breast cancer` → `Breast Cancer` turned a family-history fact into what reads as the patient's own diagnosis). **4 more rewrote correct speech** (`swelling in the ankles` → `Edema` in 2 cases, `Seasonal allergic rhinitis` → `Allergic Rhinitis` in 2 cases; the excluded errored case also turned `palpitations` into the reference heading `Palpitations Overview`). 29 were correct and 6 were the right drug with an unspoken salt suffix. None of the 11 problem edits lowers the 68/83 figure. |
| E5 | **No confidence interval, no split, no repeat runs.** With 83 correlated items in 24 cases, the 95% interval on 81.9% is wide. The LLM stages also run at temperature 0.1, so reruns are not identical. | n/a |
| E6 | **Some of the 15 failures are label errors, not system errors.** All 5 `asr_stress` failures label a drug the patient never said (see L3). In 2 of them the system *correctly* fixed the ASR error back to the spoken drug (`Clonating` → `Clonidine`, `hydroxysine` → `Hydroxyzine`), and this is scored as a failure. 6 failures name terms missing from the committed dictionary (L4). | `correction_failed_breakdown` in the audit JSON. |
| E7 | **Dictionary was patched in response to the same 25 cases (leakage).** Salt suffixes `propionate/acetonide/furoate/dipropionate` were added because of a fluticasone case. An `NSAID` medication entry plus the alias `NSA IDS` (the literal ASR output in a benchmark case) were added. So were `Sitagliptin`, `Prozac`, `Inderal` and `Zyrtec` aliases. Any rerun on those 25 cases measures a dictionary fitted to them. | Docstrings in `backend/rag/aliasing.py` and `archive/patches_applied/`. |
| E8 | **Not reproducible from git.** Six aliases exist only in the author's live Postgres (inserted by the archive patch scripts, never written to the dictionary JSON). The README says `root_cause_analysis.py` reproduces the analysis "from logged audit data", but the SQLite audit DBs are gitignored and the script also needs Postgres and the embedding model. | `db_only_patches_not_in_git`: 6. `.gitignore`. |

## 2. Label problems

| # | Finding | Evidence |
|---|---|---|
| L1 | **Stale label in `seed_dataset.json`:** case_0001 expects `Metformin` for id `MED00556`, but the committed dictionary says `MED00556 = "Metformin Hcl"`. The rename (TECHNICAL_DEBT #1) happened only in the live DB. The runner compares term *strings*, so this label fails or passes depending on which DB you have. | 2 of 5 seed labels have problems. |
| L2 | **A seed label encodes a harmful behaviour as correct:** case_0004 expects `hydrochlorothyazide` → `Lisinopril and Hydrochlorothiazide`, i.e. inserting a drug that was not said. | same |
| L3 | **Every `asr_stress` label is unrecoverable from the audio.** In all 20 of 20 `asr_stress` cases the expected medication is not the drug in the TTS script. The patient says "Prilosec" and the label is "Prozac"; the patient says "Clonidine" and the label is "Klonopin". The intended drug cannot be known from speech, so the correct system behaviour is to *not* change it and to flag it. Scoring these as `correction_failed` penalises safe behaviour. | `medication_labels_not_present_in_the_tts_script`: 20. |
| L4 | **13 of 50 distinct labeled names in the synthetic corpus are not in the committed dictionary** (or its generated aliases): e.g. `Metoprolol`, `Sitagliptin`, `Type 2 Diabetes Mellitus`, `Asthma`, `NSAIDs`, `Sulfa`, `Prozac`. A system that only corrects to dictionary terms cannot "recover" these, so they measure dictionary coverage, not the gate. | `labeled_names_not_in_dictionary_or_generated_aliases`. |
| L5 | `draft_eval_cases.json`: 7 system-suggested labels, all still `needs_review`. These are the system's own outputs: the fabricated `zzyxomab` is mapped to the real drug `Zonalon`, and `metform in` is truncated to `metform`. They must not be used as ground truth, and they are not used anywhere below. | `draft_eval_cases.rows`. |

## 3. Gate and correction-logic weaknesses

| # | Finding |
|---|---|
| G1 | **Thresholds were never validated.** 0.90 / 0.80 / 0.70 / 0.05 are judgment defaults (TECHNICAL_DEBT #2). There was no sweep, no held-out data and no risk-coverage analysis. |
| G2 | **The similarity gate checks the extractor's *guess*, not the transcript.** Retrieval runs on `normalized_term`, the LLM's proposal. If the LLM is confidently wrong and proposes a real dictionary term, all three gates pass: similarity ≈ 1.0, a wide margin, high self-reported confidence. Nothing compares the raw span with the replacement. This is how `swelling in the ankles` → `Edema` passed. |
| G3 | **Confidence is uncalibrated self-report.** It comes from a prompt rubric ("0.9+: well-known term"). No calibration data exists. |
| G4 | **The replacement text is always the canonical term.** A match through an *ingredient* alias inserts the whole combination product (`Lisinopril and Hydrochlorothiazide`); a match on a reference heading inserts `Palpitations Overview`. The dictionary has 19 ingredient aliases that point at combination products. |
| G5 | **Margin is computed between ids, but 927 lowercase terms are shared by more than one id** (921 are Disease/Treatment pairs from the merged sources). On an unscoped search (category `unknown`, or the fallback) the top two hits can be the same string, so margin ≈ 0 and the gate sends a non-ambiguous term to review. |
| G6 | **Replacement is global and case-insensitive over the whole transcript.** `apply_corrections` replaces every word-boundary occurrence of `raw_term`. A short raw span such as `list` rewrites every "list" in the note. |
| G7 | **Below the review threshold (0.80) a candidate is silently `ignored`**, not sent to review. Abstention covers only candidates that land in the 0.80–0.90 band. |
| G8 | **Identity protection hides look-alike substitutions.** If ASR outputs a different but valid drug (hydroxyzine for hydralazine), the exact-match check skips it. This is unavoidable at the text level, but no metric reports it either. |
| G9 | **Dose and unit errors are out of scope for the gate**, but nothing says so. 8 vs 80 or mg vs mcg pass through without any flag. |
| G10 | **The dictionary cannot be regenerated:** `etl/transform/merge.py` rebuilds `medical_knowledge.json` from `medications.json` (1,000 rows), which would drop the 96 medications added later by a patch. |

## 4. PHI handling (current state)

* `backend/rag/retrieve.py` logs the query text. `backend/correction/service.py` logs every extracted raw term. The Groq extractor, structurer and generator log up to 300 characters of model output on parse errors, and put it in exception messages that `api/main.py` logs with `exc_info`.
* `backend/extraction/audit_log.py` stores the **full raw transcript** in plaintext SQLite (`transcript_text`).
* `backend/pipeline.py` prints full raw and corrected transcripts to stdout.
* The full transcript is sent to Groq (a third-party cloud API) with no redaction, and there is no setting that forbids network calls.

## 5. Environment and test findings

* The test suite only imports when `sentence_transformers` and `transformers` are installed (`backend/rag/embed.py` and the experimental NER module import them at module load). With those two stubbed out, all 166 tests pass.
* From this audit environment, Hugging Face (the MiniLM embedding model) and the Groq API are not reachable and there is no Postgres server. So the production stack (Groq extraction + MiniLM + pgvector) **cannot be run here**. See the plan below.

## 6. Plan (fixed before any new data was generated)

1. **New eval set** (`eval_data/gate_eval/`): ≥ 200 synthetic cases, item-level labels by **dictionary id and acceptable output strings** (not a single term string). Explicit label types:
   * `correctable`: auto-correct to an accepted string is right.
   * `already_correct`: must not change.
   * `out_of_dictionary`, `ambiguous`, `lookalike_substitution`: there is no safe target, so any auto-correction is wrong.
   * `dose_unit`: outside the gate's job; reported separately.

   One seeded split into DEV and a sealed TEST set with recorded hashes, plus a label validator that checks every label against the dictionary. No dictionary edits are made from these cases.
2. **Score the gate directly**: per candidate, record auto-correct / review / ignore and whether the *text written into the transcript* is acceptable.
3. **Threshold selection rule (pre-registered):** sweep similarity × confidence × margin on DEV only. Choose the triple that **maximises DEV auto-correct coverage subject to: the 95% case-level bootstrap upper bound of wrong-auto-correct share (wrong ÷ auto-corrected) ≤ 3%**. Break ties toward stricter thresholds. If no triple qualifies, pick the one with the lowest upper bound and say so.
4. **Backends:** signals (extractor confidence, normalized term, top-k similarities) are collected once per backend and cached, so the sweep is deterministic. The numbers produced here use a **fully local, deterministic backend** (rule-based extractor + character-n-gram retriever over the committed dictionary). That is a different system from Groq + MiniLM, and it is labeled as such everywhere. The production backend is wired to the same harness so the owner can collect its signals where it can run.
5. TEST is run once per backend with the chosen thresholds. Every run is recorded in a ledger.
