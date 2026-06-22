# Technical Debt Report — Top 10 Before Any Real Pilot

Ranked to surface the best risk-reduction-per-effort items first, not strictly by risk alone. Items 1–4 are cheap and high-value; later items are either expensive or simply can't be resolved without real-world data.

| # | Item | Risk | Effort | Evidence |
|---|---|---|---|---|
| 1 | **Eval ground-truth labels go stale silently when the dictionary changes** | High | Low | **Directly confirmed this session.** Renaming `Metformin Hcl` → `Metformin` in the database broke `seed_dataset.json`'s hand-labeled `expected_canonical_term`, which then made `wrong_auto_correct_rate` jump from 0.000 to 0.200 on the very first real run of the new benchmark-regression tool. The system was correct; the label was wrong. Fix: a checklist step (or lightweight check) that re-validates eval labels whenever `finaldata/*.json` changes. |
| 2 | **Thresholds (0.90/0.80/0.70/0.05) are engineering-judgment defaults, never validated against real outcome data** | High | Low (once data exists) | No code change needed — just real review data + rerunning the existing eval framework. The cost is entirely in waiting for Milestone 1/2/3 of the validation roadmap, not in building anything. |
| 3 | **SOAP structuring has no automated grounding check — only a prompt instruction** | High | Medium | The correction extractor enforces verbatim grounding *programmatically* (`_postprocess_candidates` discards non-substring matches). The SOAP structurer relies entirely on the system prompt's "do not hallucinate" instruction, with no equivalent automated check before a fact reaches `ClinicalStructure`. This is an architectural inconsistency between two stages that should have matching rigor. |
| 4 | **Eval sets are far too small to trust (7 correction cases, 2 SOAP cases)** | High | Low–Medium | Active-learning tooling to grow this already exists (`backend/coverage/eval_growth.py`) — the gap is volume, not missing code. |
| 5 | **No backup/recovery strategy for SQLite audit logs or Postgres** | Medium–High | Low–Medium | Confirmed by inspection during the Reproducibility Review: all audit data lives in single local SQLite files with no replication. A disk failure loses every review package's source data. |
| 6 | **No PHI/PII handling policy** — raw patient transcripts sit in plaintext SQLite with no encryption at rest or access control | High | High | Not previously flagged this explicitly enough — audit logs built this session for "reproducibility" also mean every raw transcript is durably stored in the clear. This is a compliance blocker, not just an engineering one. |
| 7 | **Real-world audio entirely untested** — only synthetic TTS audio has ever been run through the pipeline | High | N/A | Can't be resolved by more engineering — requires the next phase (real users, real audio) by definition. |
| 8 | **Single external LLM provider (Groq), no fallback** | Medium | Medium | Mitigated but not eliminated by `benchmark_regression.py` (detects drift after the fact; doesn't provide continuity during an outage). |
| 9 | **No ongoing dictionary-coverage process** — the 95-drug fix was a one-time batch | Medium | Low | `backend/coverage/dictionary_expansion.py` already does the analysis; what's missing is a recurring cadence and a human owner, not new tooling. |
| 10 | **No inter-rater reliability process for human reviews** | Medium | Low | Process gap, not code: double-review a sample (e.g. 10%) of cases once real reviewers are active, so "system error" can be distinguished from "reviewers disagree" per the failure-triage framework's `reviewer_disagreement` category. |

## Notable pattern across items 1, 4, 5, 9, 10

Half of this list is **process debt, not code debt** — the tooling to address it already exists (eval growth, coverage analysis, benchmark regression); what's missing is a recurring human practice using it. Building more code would not fix these; running the existing code on a schedule would.
