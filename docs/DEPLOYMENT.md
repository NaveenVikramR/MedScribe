# Deployment Checklist — Medical Transcription Correction & SOAP System

Status: engineering-complete, pre-pilot. Built and verified on a single Windows
development machine; never run against real users, real audio, or real
clinician reviews.

## Required Environment Variables

| Variable | Required | Purpose | Notes |
|---|---|---|---|
| `PGHOST` | Yes | Postgres host | Default `localhost` |
| `PGPORT` | Yes | Postgres port | Default `5432` |
| `PGDATABASE` | Yes | Database name | Default `medical_transcribe` |
| `PGUSER` | Yes | Postgres user | |
| `PGPASSWORD` | Yes | Postgres password | Stored in plaintext `.env` — see Known Limitations |
| `GROQ_API_KEY` | Yes | Extraction + SOAP structuring/generation | Single external provider, no fallback |
| `GROQ_MODEL` | No | Defaults to `openai/gpt-oss-120b` (the original `llama-3.3-70b-versatile` was retired by Groq) | Pin explicitly in production; do not rely on the default tracking Groq's recommendations |
| `HF_TOKEN` | No | Higher HuggingFace rate limits for the embedding model download | Works without it, slower/rate-limited |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | No | Cosmetic, suppresses a Windows warning | |

No `.env` file should ever be committed — `.env.example` documents the shape without values.

## Database Setup

1. PostgreSQL with the `pgvector` extension available.
2. `python -m backend.rag.db` is not a standalone entrypoint — schema creation happens automatically on first ingestion via `init_db()`, which:
   - Enables the `vector` extension
   - Creates `medical_terms` (canonical terms, 384-dim embeddings, HNSW index)
   - Creates `medical_term_aliases` (salt-stripped / combo-ingredient / whitespace-normalized aliases, its own HNSW index)
3. No migration tool is in use for the Postgres schema — `init_db()` is idempotent (`CREATE ... IF NOT EXISTS`) but there is no versioned migration history. Schema changes to these two tables have all been hand-applied this session.

## Ingestion Workflow

```
python -m backend.rag.ingest
```
- Source of truth: `finaldata/medications.json`, `finaldata/diseases.json`, `finaldata/treatments.json`, combined into `finaldata/medical_knowledge.json`.
- Embeds every term (`all-MiniLM-L6-v2`, 384-dim) and upserts into `medical_terms`.
- Generates and upserts aliases into `medical_term_aliases` (`backend/rag/aliasing.py` — salt-form stripping scoped to Medication category only, whitespace normalization, combination-ingredient splitting).
- Idempotent — safe to re-run after editing the source JSON (e.g. adding new drugs, renaming a canonical term). **Re-running after a rename does not delete stale alias rows that no longer apply** — confirmed this session when renaming `Metformin Hcl` → `Metformin`; the orphaned alias had to be deleted manually. No automated cleanup exists.

## Evaluation Workflow

```
python -m backend.evaluation.run_cli --compare-to eval_data/baselines/baseline.json
python -m backend.evaluation.benchmark_regression --compare-to eval_data/baselines/benchmark_baseline.json
```
- First command: correction-only eval against `eval_data/seed_dataset.json`, with a hard safety gate on `wrong_auto_correct_rate`.
- Second command: combined correction + SOAP eval, model-identifier tracking, configurable-tolerance regression check (built this session as the drift-monitoring mechanism).
- **Run the second command weekly as a standing practice**, independent of code changes — that's how model drift on Groq's side gets caught.
- Eval set is currently 7 correction cases + 2 SOAP cases. Treat any single-digit-case metric as a smoke test, not a statistically reliable number.

## Coverage Workflow

```
python -m backend.coverage.run_coverage_report --generate-drafts
```
- Mines `extraction_audit_log` for unmatched terms, review-required terms, low-confidence retrievals, and alias-discovery candidates.
- Produces draft eval cases from real transcripts (`eval_data/draft_eval_cases.json`) — these are NOT ground truth, they require human confirmation before promotion into the seed dataset.
- Only meaningful with real production volume. At low row counts, the tool prints an explicit low-sample-size warning rather than presenting noise as a finding.

## Validation Workflow

```
python -m backend.validation.run_validation_cli --build-packages --dashboard --queue --metrics
```
- Builds `ReviewPackage`s from `extraction_audit_log` + `soap_audit_log` (pure reconstruction, no new LLM calls).
- `backend/validation/review_store.py` persists clinician judgments (`HumanReview`) — nothing in this system currently writes to that table except a human reviewer (or, in this session, hand-written synthetic records explicitly labeled as fabricated for tooling verification).
- The actual Clinical Validation phase begins only once real reviewers start using `submit_review()`.

## Backup / Recovery Considerations

**Not currently implemented — this is a real gap, not a design choice:**
- All audit data lives in local SQLite files under `eval_data/`: `extraction_audit.sqlite3`, `soap_audit_log.sqlite3`, `human_reviews.sqlite3`. Single file, no replication, no automated backup.
- Postgres database has no documented backup/restore procedure in this project.
- `finaldata/*.json` (the dictionary source of truth) is the only thing implicitly versioned, and only if it's under version control — confirm this before deployment.
- Recommendation before any real pilot: at minimum, a scheduled file-copy backup of the `eval_data/` SQLite files and a `pg_dump` schedule for Postgres. Neither exists today.

## Known Limitations

- Single external LLM provider (Groq) for extraction, structuring, and generation — no fallback if it's unavailable or changes behavior. Mitigated, not eliminated, by `benchmark_regression.py`.
- Real-world audio (accents, noise, cross-talk, multiple speakers) has never been tested — only synthetic TTS audio.
- Eval sets (correction: 7 cases, SOAP: 2 cases) are far too small to support threshold-tuning decisions; they support smoke-testing the tooling.
- Audit logs (and therefore review packages) contain raw patient transcripts in plaintext SQLite with no encryption at rest and no access control layer.
- `hallucination_rate` in SOAP evaluation is a substring-match proxy — conservative (over-counts), not precise.
- No inter-rater reliability process exists yet for human reviews — can't currently distinguish "system error" from "reviewer disagreement."
- Eval ground-truth labels must be manually kept in sync with intentional dictionary changes — confirmed this session: renaming a canonical term broke an eval label silently until investigated (see `TECHNICAL_DEBT.md`).
