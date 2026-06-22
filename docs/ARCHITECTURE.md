# Architecture Review

## System Diagram

```
Audio File
   │
   ▼
┌─────────────────────────┐
│ Transcription            │  backend/transcription/
│ (FasterWhisper, offline) │
└───────────┬──────────────┘
            │ raw_transcript
            ▼
┌─────────────────────────────────────────────────────────────┐
│ Correction Service                  backend/correction/      │
│                                                                │
│  Extraction (Groq) → Identity Protection → RAG Retrieval      │
│       │                    │                  │               │
│       │                    │                  ▼               │
│       │                    │            backend/rag/           │
│       │                    │         (pgvector, aliases)       │
│       │                    │                  │               │
│       └────────────────────┴──────► Decision Engine            │
│                                   (AND-gate + margin gating)   │
└───────────────────────────────┬───────────────────────────────┘
                                 │ corrected_transcript
                                 ▼
┌─────────────────────────────────────────────────────────────┐
│ SOAP Generation                          backend/soap/        │
│                                                                │
│  Structurer (Groq) → ClinicalStructure → Generator (Groq)     │
│                                                  │              │
│                                                  ▼              │
│                                              SOAPNote           │
└───────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────┐
│ Audit Logging (SQLite)                                        │
│   extraction_audit_log  +  soap_audit_log                     │
│   (raw/corrected text, decisions, structure, note, model ids) │
└───────────────────────────────┬───────────────────────────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            ▼                    ▼                    ▼
  backend/evaluation/   backend/coverage/    backend/validation/
  (labeled eval sets,   (mines audit log     (ReviewPackage +
   baseline diffing,     for coverage gaps,   HumanReview +
   benchmark regression) alias suggestions,   metrics + dashboard
                          draft eval cases)    + review queue)
```

## Component Inventory

| Component | Responsibility | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| `backend/transcription/` | Audio → raw text (offline ASR) | `.wav`/`.mp3` file | `TranscriptionResult.text` | FasterWhisper (local model) |
| `backend/correction/extractor.py` | LLM extraction of medical term candidates | Raw transcript | `list[ExtractionCandidate]` (raw_term, normalized_term, category, confidence, model) | Groq API |
| `backend/correction/engine.py` | Pure decision logic: identity protection, AND-gate, margin gating | `ExtractionCandidate` + RAG matches | `CandidateAudit`, `AppliedCorrection`/`ReviewFlag` | None (pure functions) |
| `backend/correction/service.py` | Orchestrates extraction → identity check → retrieval → engine | Raw transcript | `CorrectionResult` | extractor, engine, rag |
| `backend/rag/` | Vector similarity retrieval against canonical terms + aliases | Query string | `list[MedicalMatch]` (term, similarity, matched_via) | Postgres + pgvector, `all-MiniLM-L6-v2` |
| `backend/extraction/audit_log.py` | Persists every correction decision | `CandidateAudit` list | SQLite rows | SQLite (`extraction_audit.sqlite3`) |
| `backend/soap/structurer.py` | LLM extraction of corrected transcript into 8-section clinical schema | Corrected transcript | `ClinicalStructure` | Groq API |
| `backend/soap/generator.py` | LLM generation of SOAP prose from structured data (not raw text) | `ClinicalStructure` | `SOAPNote` | Groq API |
| `backend/soap/service.py` | Orchestrates structurer → generator | Corrected transcript | `SOAPNote` | structurer, generator |
| `backend/soap/audit_log.py` | Persists structured output + SOAP note per transcript | `ClinicalStructure`, `SOAPNote` | SQLite rows | SQLite (`soap_audit_log.sqlite3`) |
| `backend/evaluation/` | Labeled-eval-set accuracy measurement, fault-tree failure attribution, baseline diffing, benchmark regression | Eval case JSON + live pipeline | `EvalReport`, regression pass/fail | correction + SOAP services |
| `backend/coverage/` | Mines audit logs for dictionary gaps, alias suggestions, draft eval cases | Audit log rows | Ranked reports, draft cases | extraction_audit_log |
| `backend/validation/` | ReviewPackage construction, HumanReview persistence, acceptance metrics, dashboard, priority queue | Audit logs + human input | Reports, prioritized queue | both audit logs |
| `backend/pipeline.py` | End-to-end CLI: audio → transcription → correction → SOAP → audit logging | Audio file | Console output + persisted audit rows | all of the above |

## Design Principles Actually Enforced (not aspirational)

- **Two-stage SOAP generation is deliberate, not incidental**: structuring and generation are separate LLM calls so a failure can be attributed to "the fact was never extracted" vs. "the fact was extracted but mangled in prose" — verified useful during this session's failure-triage design.
- **RAG is the final authority, never the LLM's raw guess**: `normalized_term` only ever drives a search query; the inserted text always comes from a verified dictionary match.
- **Audit logs are designed to make every downstream artifact (review packages, eval cases) reconstructible without new LLM calls** — confirmed working in the Reproducibility Review.
- **Identity protection and margin gating are independent of the final action label** — a candidate's margin is computed and logged even when the action never reaches the margin-check branch, which is what makes Phase 5's `low_margin` priority trigger meaningfully different from `review_required`.
