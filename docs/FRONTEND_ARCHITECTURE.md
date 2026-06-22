# Frontend Architecture — Medical Transcription Correction & SOAP System

## 0. Backend reality check (read before anything else)

Inspected the entire `backend/` tree. Findings:

- **No HTTP API exists.** `fastapi` + `uvicorn` are in `requirements.txt` but never
  imported or instantiated anywhere (`grep -rl "FastAPI|Flask|uvicorn|@app\." **/*.py` → zero
  hits outside `venv/`). Every entry point today is a CLI script
  (`backend/pipeline.py`, `backend/evaluation/run_cli.py`, etc.) calling Python
  functions directly.
- **`frontend/` is an empty directory.** Nothing to preserve, nothing to migrate.
- The actual pipeline logic is real, tested, and stable — it just has no network
  boundary in front of it yet. That boundary is the smallest backend change
  this plan proposes (Section 4).

Everything below is designed around the **existing dataclasses**, found in:

| File | Dataclasses |
|---|---|
| `backend/transcription/engine.py` | `TranscriptionResult` |
| `backend/correction/models.py` | `CorrectionConfig`, `AppliedCorrection`, `ReviewFlag`, `CandidateAudit`, `CorrectionResult` |
| `backend/soap/models.py` | `MedicationItem`, `ConditionItem`, `ProcedureItem`, `SymptomItem`, `AllergyItem`, `VitalItem`, `AssessmentItem`, `PlanItem`, `ClinicalStructure`, `SOAPNote` |
| `backend/validation/models.py` | `ReviewPackage`, `AuditSummary`, `CorrectionRecord`, `ReviewRequiredItem` |
| `backend/evaluation/models.py` | `EvalReport`, `StageMetrics`, `TermOutcome` |

These are dataclasses, not Pydantic models, but their field shapes translate 1:1
into Pydantic response models with no redesign — that's the point of building
the API on top of what already exists.

---

## 1. API integration plan

### 1.1 What already produces the right data, with no new logic

| Need | Existing function | Returns |
|---|---|---|
| Transcribe audio | `backend.transcription.engine.transcribe(model, path)` | `TranscriptionResult` |
| Correct transcript | `backend.correction.service.correct_transcript(text)` | `CorrectionResult` |
| Generate SOAP note | `backend.soap.service.generate_soap_from_transcript(text)` | `SOAPNote` (has `.structured_source: ClinicalStructure`) |
| Reconstruct one case's full audit trail (no new LLM calls) | `backend.validation.package_builder.build_review_package(transcript_id)` | `ReviewPackage` |
| List every case that has ever been audited | `backend.validation.package_builder.build_all_review_packages()` | `list[ReviewPackage]` |

`backend/pipeline.py`'s `run_pipeline()` already wires the first three together
end-to-end for the CLI — the new endpoint is a thin HTTP wrapper around that
exact same call sequence, not a reimplementation.

### 1.2 Missing endpoints — smallest necessary backend change

There is no FastAPI app, so **one new file**, `backend/api/main.py`, plus a
`backend/api/schemas.py` translating the existing dataclasses to Pydantic
response models. No changes to any existing module's internals.

```
backend/api/
├── __init__.py
├── main.py          # FastAPI() app, CORS, the 4 routes below
└── schemas.py        # Pydantic mirrors of the dataclasses in section 0
```

**Routes** (smallest set that the CLI doesn't already give you for free):

| Method | Path | Request | Response | Backed by |
|---|---|---|---|---|
| `POST` | `/api/process` | `multipart/form-data` (audio file) | `ProcessResult` (raw transcript + correction result + SOAP note, see schema below) | `transcribe()` → `correct_transcript()` → `generate_soap_from_transcript()`, run in sequence, audio saved to a temp path |
| `GET` | `/api/review-packages` | — | `list[ReviewPackageSummary]` | `build_all_review_packages()` |
| `GET` | `/api/review-packages/{case_id}` | — | `ReviewPackage` | `build_review_package(case_id)` |
| `GET` | `/api/demo-cases` | — | `list[DemoCase]` | reads `eval_data/corpus_pipeline_results.json` directly (already-computed, static — no new pipeline logic) |

`ProcessResult` (the only genuinely new shape, and it's a flat composition of
existing dataclasses, not an invented one):

```python
class ProcessResult(BaseModel):
    transcript_id: str
    raw_transcript: str
    corrected_transcript: str
    corrections: list[AppliedCorrectionSchema]      # mirrors AppliedCorrection
    review_flags: list[ReviewFlagSchema]            # mirrors ReviewFlag
    audit_log: list[CandidateAuditSchema]           # mirrors CandidateAudit
    structured_output: ClinicalStructureSchema       # mirrors ClinicalStructure
    soap_note: SOAPNoteSchema                        # subjective/objective/assessment/plan
    timings: dict[str, float]                        # {"transcription_s", "correction_s", "soap_s"}
```

This endpoint also calls the **existing** `log_audit_entries()` /
`log_soap_output()` so every upload automatically becomes a reviewable case
in `/api/review-packages` — audit logging isn't new, it's already called by
`backend/pipeline.py`; `/api/process` just calls the same functions.

Nothing else is proposed. No auth, no users, no job queue, no websockets —
the pipeline runs synchronously inside the request (it already does, in the
CLI; a 10–30s response time for a few-minute clip is acceptable in a portfolio
demo and avoids inventing polling/job infrastructure that isn't there today).

### 1.3 Frontend-side API service layer

Plain `fetch` wrapper, no codegen, no axios (one less dependency):

```
src/api/
├── client.ts        # base fetch wrapper: baseURL, JSON parsing, error normalization
├── types.ts          # TypeScript interfaces mirroring schemas.py 1:1
├── processApi.ts      # uploadAndProcess(file): Promise<ProcessResult>
└── reviewApi.ts       # listReviewPackages(), getReviewPackage(caseId)
```

Each `...Api.ts` file is 1–2 functions — no generic "ApiService" abstraction
class, no interceptor framework. A simple service layer means simple
functions, not a smaller enterprise pattern.

---

## 2. State management approach

- **React Query** for everything that touches the network: the upload mutation,
  review-package list/detail queries, demo-case query. This is the actual
  reason to bring React Query in — it replaces manually-written
  loading/error/cache state for 4 endpoints.
- **Local component state** (`useState`) for: selected tab, selected demo case,
  upload progress/drag state, accordion expand/collapse in audit views.
- **One Context, maybe**: `ActiveCaseContext` — holds "which ProcessResult (or
  ReviewPackage) is currently being viewed across Results/Audit tabs", because
  that value is read by sibling tab components that aren't in a parent-child
  relationship with the upload form. This is the one case in the app where
  prop-drilling would actually hurt; everything else stays as props.
- **No Redux.** Nothing in this app needs cross-cutting client state mutated
  from many unrelated places — it's a single-case-at-a-time viewer.

---

## 3. Page hierarchy

```
/                      → UploadPage           (Phase 1)
/results/:caseId       → ResultsPage          (Phase 2) — tabs: Transcript | Corrections | SOAP Note
/results/:caseId/audit → AuditPage            (Phase 3) — fault-tree / explainability view
/demo                  → DemoPage             (Phase 3) — pick a pre-baked corpus case, jumps into ResultsPage/AuditPage with no upload
```

4 routes. No nested auth-gated layouts, no role-based route guards (explicitly
out of scope). `react-router-dom` v6, no Next.js, no SSR.

---

## 4. Component hierarchy

```
App
└── AppLayout                          (header, nav between Upload/Demo, content outlet)
    ├── UploadPage
    │   ├── AudioDropzone                (drag-drop + file picker, accepts .wav/.mp3)
    │   ├── UploadProgress                (stage indicator while POST /api/process is in flight)
    │   └── (on success → navigate to /results/:caseId)
    │
    ├── ResultsPage
    │   ├── CaseHeader                    (case id, timings, model identifiers)
    │   ├── ResultsTabs                    (Transcript | Corrections | SOAP Note | → Audit link)
    │   │   ├── TranscriptTab
    │   │   │   ├── TranscriptDiffView      (raw vs corrected, inline highlight of changed spans)
    │   │   ├── CorrectionsTab
    │   │   │   ├── CorrectionsTable        (original → corrected, similarity, category)
    │   │   │   └── ReviewFlagsList         (flagged-for-review items, distinct styling)
    │   │   └── SoapNoteTab
    │   │       ├── SoapSectionCard × 4      (Subjective/Objective/Assessment/Plan)
    │   │       └── ClinicalStructurePanel    (collapsible: medications/conditions/.../plan_items)
    │
    ├── AuditPage
    │   ├── AuditSummaryCard               (AuditSummary counts: corrected/flagged/ignored/etc.)
    │   ├── CandidateAuditTable             (every CandidateAudit row: raw_term, action, similarity, top1/top2, margin)
    │   ├── PriorityFlagsBanner             (priority_flags + priority_score from ReviewPackage)
    │   └── FaultTreeExplainer              (per-failure: which stage — dictionary/extraction/normalization/retrieval/threshold)
    │
    └── DemoPage
        ├── DemoCaseGrid                    (cards from /api/demo-cases — category, difficulty, outcome badge)
        └── (on select → navigate to /results/:caseId using the demo case's case_id)

Shared/
├── StagePill            (small status badge: ok / corrected / flagged / failed — reused across tabs)
├── SimilarityBadge        (color-coded 0.0–1.0 score chip)
├── Spinner / EmptyState / ErrorBanner
└── Tabs (generic, used by ResultsTabs)
```

---

## 5. Folder structure

```
frontend/
├── index.html
├── vite.config.ts
├── tailwind.config.ts
├── tsconfig.json
├── package.json
└── src/
    ├── main.tsx
    ├── App.tsx                      # routes only
    ├── api/
    │   ├── client.ts
    │   ├── types.ts
    │   ├── processApi.ts
    │   └── reviewApi.ts
    ├── context/
    │   └── ActiveCaseContext.tsx
    ├── pages/
    │   ├── UploadPage.tsx
    │   ├── ResultsPage.tsx
    │   ├── AuditPage.tsx
    │   └── DemoPage.tsx
    ├── components/
    │   ├── layout/
    │   │   └── AppLayout.tsx
    │   ├── upload/
    │   │   ├── AudioDropzone.tsx
    │   │   └── UploadProgress.tsx
    │   ├── results/
    │   │   ├── CaseHeader.tsx
    │   │   ├── ResultsTabs.tsx
    │   │   ├── TranscriptDiffView.tsx
    │   │   ├── CorrectionsTable.tsx
    │   │   ├── ReviewFlagsList.tsx
    │   │   ├── SoapSectionCard.tsx
    │   │   └── ClinicalStructurePanel.tsx
    │   ├── audit/
    │   │   ├── AuditSummaryCard.tsx
    │   │   ├── CandidateAuditTable.tsx
    │   │   ├── PriorityFlagsBanner.tsx
    │   │   └── FaultTreeExplainer.tsx
    │   ├── demo/
    │   │   └── DemoCaseGrid.tsx
    │   └── shared/
    │       ├── StagePill.tsx
    │       ├── SimilarityBadge.tsx
    │       ├── Spinner.tsx
    │       ├── EmptyState.tsx
    │       └── ErrorBanner.tsx
    └── hooks/
        ├── useProcessAudio.ts        # React Query mutation wrapper
        ├── useReviewPackages.ts      # React Query query wrapper
        └── useDemoCases.ts
```

---

## 6. Wireframe-level layout descriptions

**UploadPage** — centered card, max-width ~600px, vertical stack: title +
one-line description, large dashed-border dropzone (click or drag), filename
chip once selected, primary "Process Audio" button below. On submit: dropzone
content swaps for a 3-step progress list (Transcribing → Correcting → Generating
SOAP note), each step ticking from pending → active spinner → done checkmark
as the single request resolves (the backend runs them in order; the frontend
just renders elapsed-time-based or all-at-once based on the response — no
fake streaming).

**ResultsPage** — full-width header bar: case id (mono font), 3 timing chips
(transcription/correction/soap), link to Audit view, top-right. Below it, a
horizontal tab bar (Transcript / Corrections / SOAP Note). Transcript tab:
two-column or stacked diff — raw text on top in muted gray, corrected text
below with changed terms underlined/highlighted in a accent color, hover
shows the similarity score as a tooltip. Corrections tab: simple table,
columns Original | Corrected | Category | Similarity (colored chip), flagged
items in a separate list below with a warning-toned left border. SOAP Note
tab: 4 stacked cards (S/O/A/P), each a labeled paragraph block; below them a
collapsible "View structured data" panel listing the 8 `ClinicalStructure`
sections as small chip-lists.

**AuditPage** — summary stat row at top (7 numbers from `AuditSummary` as
small stat cards). Below: priority flags as a colored banner if any exist
(`review_required`, `low_margin`, etc., from `priority_flags`). Main content:
a dense table, one row per `CandidateAudit` — raw term, action badge, matched
term, similarity, top1/top2 + margin shown as a small inline bar comparison.
Each row expandable to show the fault-tree explanation text (plain-language
mapping of `failure_category` → "the corrected dictionary entry exists, but
similarity fell below the auto-correct threshold" style copy, computed
client-side from the existing fields — no new backend logic needed).

**DemoPage** — responsive grid of cards, one per entry in
`eval_data/corpus_pipeline_results.json`: category + difficulty as a small
label pair, a 2-line transcript excerpt, an outcome badge (success/partial/
failed, derived from `item_results` the same way `analyze_corpus_pipeline_results.py`
already does). Clicking a card routes straight into `ResultsPage`/`AuditPage`
for that case — no re-running the pipeline, just rendering already-computed
data, exactly mirroring what `replay_corpus_results.py` reconstructs.

---

## 7. Implementation roadmap

**Phase 1 — Layout, routing, upload flow**
1. Scaffold Vite + React + TS + Tailwind in `frontend/`.
2. `AppLayout`, `App.tsx` routes (react-router-dom), the 4 page shells (empty).
3. `backend/api/` — `main.py` + `schemas.py`, just the `/api/process` route.
4. `api/client.ts`, `types.ts`, `processApi.ts`, `useProcessAudio.ts`.
5. `AudioDropzone` + `UploadProgress` + wire `UploadPage` end-to-end:
   upload → `POST /api/process` → navigate to `/results/:caseId` with the
   result held in `ActiveCaseContext` (no refetch needed for the case that
   was just processed).

**Phase 2 — Processing visualization, results tabs**
1. `ResultsPage` + `ResultsTabs` + `CaseHeader`.
2. `TranscriptDiffView`, `CorrectionsTable`, `ReviewFlagsList`.
3. `SoapSectionCard` × 4, `ClinicalStructurePanel`.
4. Polish the upload progress stages to reflect real timings from `timings`.

**Phase 3 — Audit/explainability views, demo dataset integration**
1. `backend/api/main.py` — add `/api/review-packages`, `/api/review-packages/{case_id}`, `/api/demo-cases`.
2. `reviewApi.ts`, `useReviewPackages.ts`, `useDemoCases.ts`.
3. `AuditPage` with `AuditSummaryCard`, `CandidateAuditTable`, `PriorityFlagsBanner`, `FaultTreeExplainer`.
4. `DemoPage` + `DemoCaseGrid`, routing demo cases into Results/Audit views.

**Phase 4 — UI polish**
1. Loading/empty/error states everywhere via `Spinner` / `EmptyState` / `ErrorBanner`.
2. Responsive pass (mobile dropzone, table → card collapse on Audit page).
3. Color system for `SimilarityBadge`/`StagePill` (consistent thresholds: ≥0.90 green, 0.80–0.90 amber, <0.80 red — matching `CorrectionConfig`'s actual thresholds, not arbitrary ones).
4. Empty/loading skeletons, transition polish, README with screenshots for portfolio presentation.

---

## 8. Portfolio framing notes

What this demonstrates, concretely, to a reviewer: a real multi-stage ML
pipeline (ASR → LLM extraction → vector retrieval → LLM generation) made
*inspectable* — not just "upload audio, get a note," but a working
explainability surface (Audit view) on top of a system that audits its own
decisions by construction. That's the differentiator over a generic
Whisper-wrapper demo, and it's already true of the backend; the frontend's
job is to surface it, not to invent it.
