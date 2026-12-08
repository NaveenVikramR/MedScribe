# Pre-registration: larger confirmation set (written before any data exists)

**Why**

The sealed TEST split produced 34 auto-corrections with 0 wrong. With that
few auto-corrections, the exact 95% upper bound on the wrong-AC share is
10.3% (`docs/RESULTS.md` §4). That is too wide to say anything strong. TEST
has been used once and must not be re-used or enlarged. So a new,
independent confirmation set is generated and evaluated once, with
everything frozen.

**Fixed now, before generation**

| | |
|---|---|
| Data | 1000 new synthetic cases from `scripts/gate_eval/generate_corpus.py --confirm`. Same templates and noise models, new seed **20261208**, case ids `conf_0000`–`conf_0999`. Written to `eval_data/gate_eval/confirm.json` and hash-locked in `confirm_manifest.json`. |
| Labels | Must pass `validate_labels.py` (same checks as DEV/TEST) before the run. Labels are not edited after the run. Any label problem found later goes to `label_errata.json` and a post-hoc analysis, as in `RESULTS.md` §5. |
| Backend | Offline (`local`). The production backend is not run on this set: the Groq free-tier quota makes 1000 cases infeasible. |
| Configuration | Frozen: DEV-chosen thresholds **0.87 / 0.45 / 0.20** with the fixed logic, and legacy (0.90 / 0.70 / 0.05, legacy logic) for comparison. The ablation variants are the same ones as in the TEST report. Nothing is re-tuned. |
| Primary outcome | Number of wrong auto-corrections and the exact (Clopper–Pearson) 95% interval of the wrong-AC share at the chosen thresholds. |
| Secondary | Auto-correct rate, review rate, recall on correctable items, correctable left silent, all with case-level bootstrap intervals (2000 resamples, seed 0). The same figures are given for legacy and the ablations. |
| Runs | Exactly one, through `final_test_run.py --backend local --split confirm`. It is recorded in `results/test_ledger.json`, and a second run is refused without `--force-rerun "<reason>"`. |
| Reporting | Whatever the result, it goes into `docs/RESULTS.md`, including if it shows wrong auto-corrections. |

**Expected size:** on TEST, about 3.9 gated decisions per case and a 7.2%
auto-correct rate. So 1000 cases should give about 280 auto-corrections.
* If none is wrong, the exact upper bound would be about 1.3%.
* If 1–3 are wrong, the bound would be about 2–3%.

**What this can and cannot show:** it shrinks sampling uncertainty for
*this synthetic distribution*. It uses the same generator, templates and
vocabulary as DEV and TEST. So it says nothing new about real transcripts,
real ASR or OCR output, or the production backend.
